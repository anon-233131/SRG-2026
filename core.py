from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import numpy as np
import networkx as nx

# Optional Numba acceleration
try:
    import numba as nb
    njit = nb.njit
except Exception:  # pragma: no cover
    def njit(*args, **kwargs):
        def deco(f):
            return f
        return deco


# ---- Configuration dataclass ----

@dataclass
class SimConfig:
    n_agents: int
    m_dimensions: int
    alpha: float
    beta: float
    epsilon: float
    gamma: float
    sigma: float
    timesteps: int
    save_history: bool
    snapshot_every: int
    ma_window_cycles: int
    ma_series: str  # none|final|downsampled|full
    ma_downsample_every: int
    mu_series: bool
    float_dtype: str = "float32"


# ---- Initialization helpers ----

def init_states_beta(
    n: int,
    m: int,
    alpha: float,
    beta: float,
    dtype=np.float32,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Initialize agent state vectors via Beta(alpha,beta) on [0,1] then map to [-1,1].

    If ``rng`` is provided, it is used for deterministic initialization; otherwise a
    fresh default_rng is created (non-deterministic).
    """
    if rng is None:
        rng = np.random.default_rng()
    states01 = rng.beta(alpha, beta, size=(n, m)).astype(dtype)
    states = (2.0 * states01 - 1.0).astype(dtype)
    return states


# ---- Graph helpers (CSR) ----

def graph_to_csr(g: nx.Graph, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an undirected graph to CSR arrays (indptr, indices)."""
    indptr = np.zeros(n + 1, dtype=np.int64)
    indices_list = []
    count = 0
    for u in range(n):
        nbrs = list(g.neighbors(u))
        indices_list.extend(nbrs)
        count += len(nbrs)
        indptr[u + 1] = count
    indices = np.asarray(indices_list, dtype=np.int64)
    return indptr, indices


# ---- Moving average helpers (cycle-based) ----

@dataclass
class CycleMA:
    """Per-agent, per-dimension simple moving average over last w cycles.

    Each cycle is defined as n_agents asynchronous steps. On each cycle boundary,
    we snapshot the full state (n,m) into a ring buffer of length w, and update
    a running sum (n,m). The current MA is runsum / min(count, w).
    """
    ring: np.ndarray  # shape (w, n, m)
    runsum: np.ndarray  # shape (n, m)
    w: int
    ptr: int = 0
    count: int = 0

    @staticmethod
    def create(n: int, m: int, w: int, dtype=np.float32) -> "CycleMA":
        ring = np.zeros((w, n, m), dtype=dtype)
        runsum = np.zeros((n, m), dtype=dtype)
        return CycleMA(ring=ring, runsum=runsum, w=w, ptr=0, count=0)

    def ingest(self, state: np.ndarray) -> None:
        """Ingest one cycle snapshot (state shape (n,m))."""
        old = self.ring[self.ptr]
        self.runsum += state - old
        self.ring[self.ptr] = state
        self.ptr = (self.ptr + 1) % self.w
        self.count += 1

    def final(self) -> np.ndarray:
        denom = min(self.count, self.w)
        if denom <= 0:
            return np.zeros_like(self.runsum)
        return self.runsum / float(denom)


# ---- Simulation core ----

def _softmax_pick(logits: np.ndarray, u: float) -> int:
    """Pick an index from softmax(logits) using a uniform u in [0,1)."""
    mx = np.max(logits)
    ex = np.exp(logits - mx)
    cdf = np.cumsum(ex)
    cdf /= cdf[-1]
    return int(np.searchsorted(cdf, u, side="left"))


@njit(cache=True)
def _softmax_pick_njit(logits: np.ndarray, u: float) -> int:
    mx = np.max(logits)
    ex = np.exp(logits - mx)
    s = np.sum(ex)
    acc = 0.0
    for k in range(ex.size):
        acc += ex[k] / s
        if u < acc:
            return k
    return ex.size - 1


@njit(cache=True)
def simulate_chunk_njit(
    state: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    senders: np.ndarray,
    u_nei: np.ndarray,
    u_dim: np.ndarray,
    u_acc: np.ndarray,
    u_fb: np.ndarray,
    alpha: float,
    beta: float,
    epsilon: float,
    gamma: float,
    sigma: float,
    n_agents: int,
    # snapshots
    save_hist: bool,
    snap_every: int,
    snaps: np.ndarray,
    snap_index_arr: np.ndarray,
    # cycle-based moving average buffers
    ma_ring: np.ndarray,      # shape (w_cyc, n, m)
    ma_runsum: np.ndarray,    # shape (n, m)
    w_cyc: int,
    ma_ptr_in: int,
    cyc_count_in: int,
    # optional mu per-cycle series
    keep_mu_series: bool,
    mu_series: np.ndarray,    # shape (n_cycles_total, m) or (0,0)
    mu_idx_in: int,
    # optional MA per-cycle series (per-agent)
    keep_ma_series: bool,
    ma_series: np.ndarray,    # shape (n_cycles_kept, n, m) or (0,0,0)
    ma_stride: int,
    ma_idx_in: int,
    t0: int,
):
    n, m = state.shape
    L = senders.shape[0]
    logits = np.zeros(m, dtype=state.dtype)

    si = snap_index_arr[0]
    ma_ptr = ma_ptr_in
    cyc_count = cyc_count_in
    mu_idx = mu_idx_in
    ma_idx = ma_idx_in

    for step in range(L):
        t = t0 + step
        i = int(senders[step])
        a = int(indptr[i])
        b = int(indptr[i + 1])
        deg = b - a
        if deg <= 0:
            continue
        j = int(indices[a + int(u_nei[step] * deg)])

        # softmax pick dimension
        for k in range(m):
            logits[k] = beta * state[i, k]
        y = _softmax_pick_njit(logits, float(u_dim[step]))

        # Receiver acceptance
        p_acc = 1.0 / (1.0 + np.exp(-beta * state[j, y]))
        z_j = 1.0 if u_acc[step] < p_acc else -1.0

        # Feedback
        z_ij = z_j if (u_fb[step] >= epsilon) else gamma

        # Sender update on y
        state[i, y] = (1.0 - alpha) * state[i, y] + alpha * z_ij

        # Receiver update on y (only if accepted)
        if z_j > 0.0:
            state[j, y] = (1.0 - alpha) * state[j, y] + alpha * 1.0

        # Decay other dims on receiver
        if sigma != 0.0:
            for k in range(m):
                if k != y:
                    state[j, k] = (1.0 - alpha * sigma) * state[j, k] - alpha * sigma

        # Snapshots by step (downsampled)
        if save_hist and snap_every > 0:
            if t % snap_every == 0:
                if si < snaps.shape[0]:
                    for a2 in range(n):
                        for k in range(m):
                            snaps[si, a2, k] = state[a2, k]
                    si += 1

        # Cycle boundary: ingest state into MA ring, record mu if requested
        if ((t + 1) % n_agents) == 0:
            # Update MA ring/runsum: runsum += state - old
            old = ma_ring[ma_ptr]
            for a2 in range(n):
                for k in range(m):
                    v = state[a2, k]
                    ma_runsum[a2, k] += v - old[a2, k]
                    ma_ring[ma_ptr, a2, k] = v
            ma_ptr += 1
            if ma_ptr == w_cyc:
                ma_ptr = 0
            cyc_count += 1

            # mu per cycle if enabled
            if keep_mu_series and mu_idx < mu_series.shape[0]:
                for k in range(m):
                    s = 0.0
                    for a2 in range(n):
                        s += state[a2, k]
                    mu_series[mu_idx, k] = s / float(n)
                mu_idx += 1

            # MA per cycle if enabled (downsampled by stride)
            if keep_ma_series:
                if (cyc_count % ma_stride) == 0:
                    if ma_idx < ma_series.shape[0]:
                        denom = float(w_cyc) if cyc_count >= w_cyc else float(cyc_count)
                        if denom <= 0.0:
                            for a2 in range(n):
                                for k in range(m):
                                    ma_series[ma_idx, a2, k] = 0.0
                        else:
                            inv_den = 1.0 / denom
                            for a2 in range(n):
                                for k in range(m):
                                    ma_series[ma_idx, a2, k] = ma_runsum[a2, k] * inv_den
                        ma_idx += 1

    snap_index_arr[0] = si
    return ma_ptr, cyc_count, mu_idx, ma_idx


def resolve_sigma(sigma: str | float, m: int) -> float:
    if isinstance(sigma, str) and sigma.lower() == "auto":
        return 1.0 / (10.0 * m)
    return float(sigma)


def resolve_timesteps(timesteps: str | int, m: int) -> int:
    if isinstance(timesteps, str) and timesteps.lower() == "auto":
        return m * 500000
    return int(timesteps)
