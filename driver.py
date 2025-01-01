import os
import sys
import math
import tempfile
import shutil
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml
import networkx as nx

core = None


def _get_core():
    global core
    if core is None:
        import core as _core
        core = _core
    return core


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _expand_sweep(sweep_cfg: Dict[str, Any], model_keys: List[str]) -> List[Dict[str, Any]]:
    """Expand sweep section supporting list, range, and logspace types.

    Example:
      sweep:
        epsilon: {type: range, start: 0.0, stop: 0.5, step: 0.1}
        gamma: {type: list, values: [-1.0, 0.0]}
        m_dimensions: {type: logspace, start: 0, stop: 3, num: 4, base: 2}
    """
    from itertools import product
    if not sweep_cfg:
        return [{}]

    generated: Dict[str, List[Any]] = {}
    for key, spec in sweep_cfg.items():
        if key not in model_keys:
            continue
        if isinstance(spec, list):
            generated[key] = list(spec)
            continue
        if not isinstance(spec, dict):
            generated[key] = [spec]
            continue
        t = str(spec.get("type", "list")).lower()
        if t == "list":
            vals = spec.get("values", [])
            generated[key] = list(vals)
        elif t == "range":
            start = float(spec["start"])
            stop = float(spec["stop"])
            step = float(spec["step"])
            # inclusive stop
            arr = np.arange(start, stop + step, step)
            generated[key] = np.round(arr, 6).tolist()
        elif t == "logspace":
            start = float(spec["start"])  # exponent start
            stop = float(spec["stop"])   # exponent stop
            num = int(spec["num"])       # number of samples
            base = float(spec.get("base", 10))
            arr = np.logspace(start, stop, num, base=base)
            generated[key] = np.round(arr, 6).tolist()
        else:
            raise ValueError(f"Unsupported sweep type: {t}")

    keys = list(generated.keys())
    vals = [generated[k] for k in keys]
    combos: List[Dict[str, Any]] = []
    for tup in product(*vals):
        combos.append(dict(zip(keys, tup)))
    return combos


def _resolve_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    model = cfg.get("model", {})
    recording = cfg.get("recording", {})
    run = cfg.get("run", {})
    network = cfg.get("network", {})

    # Local helpers mirror core.resolve_* to avoid importing core too early
    def _resolve_sigma_local(sigma: str | float, m: int) -> float:
        if isinstance(sigma, str) and str(sigma).lower() == "auto":
            return 1.0 / (10.0 * m)
        return float(sigma)

    def _resolve_timesteps_local(timesteps: str | int, m: int) -> int:
        if isinstance(timesteps, str) and str(timesteps).lower() == "auto":
            return m * 500000
        return int(timesteps)

    m = int(model["m_dimensions"])
    # sigma/timesteps stay unresolved here so per-run sweeps can resolve them from each run's m
    sigma_resolved = _resolve_sigma_local(model.get("sigma", "auto"), m)
    timesteps_resolved = _resolve_timesteps_local(model.get("timesteps", "auto"), m)

    # MA window resolution is deferred per-run (depends on each run's m and T)
    recording["ma_window_mode"] = str(recording.get("ma_window_mode", "auto")).lower()
    if "ma_window_cycles" in recording:
        val = recording["ma_window_cycles"]
        if val is None:
            recording["ma_window_cycles"] = "auto"
        elif isinstance(val, str):
            recording["ma_window_cycles"] = val
        else:
            recording["ma_window_cycles"] = max(1, int(val))
    else:
        recording["ma_window_cycles"] = "auto"
    if "moving_avg_pct" in recording and "moving_avg_percentage" not in recording:
        recording["moving_avg_percentage"] = float(recording["moving_avg_pct"])
    elif "moving_avg_percentage" in recording:
        try:
            recording["moving_avg_percentage"] = float(recording["moving_avg_percentage"])
        except Exception:
            recording["moving_avg_percentage"] = 0.01

    # chunk size in steps for streaming RNG and updates
    recording["metrics_chunk_rows"] = int(recording.get("metrics_chunk_rows", 200000))

    recording["ma_series"] = str(recording.get("ma_series", "final")).lower()
    recording["ma_downsample_every"] = int(recording.get("ma_downsample_every", 10))
    if recording["ma_downsample_every"] < 1:
        recording["ma_downsample_every"] = 1
    recording["mu_series"] = bool(recording.get("mu_series", False))
    recording["save_initial_state"] = bool(recording.get("save_initial_state", True))

    cfg["model"] = model
    cfg["recording"] = recording
    cfg["run"] = run
    cfg["network"] = network
    return cfg


def _print_progress(prefix: str, current: int, total: int, width: int = 40) -> None:
    """Simple ASCII progress bar to stdout."""
    if total <= 0:
        total = 1
    ratio = max(0.0, min(1.0, float(current) / float(total)))
    filled = int(ratio * width)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(f"\r{prefix} [{bar}] {current}/{total} ({ratio*100:.1f}%)")
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def _make_graph(model: Dict[str, Any], network: Dict[str, Any], seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build the interaction graph; returns (indptr, indices, effective_network).

    effective_network describes the graph actually used (library graphs may
    override the configured ws parameters) and is recorded in meta.yaml.
    """
    c = _get_core()
    n = int(model["n_agents"])
    if network.get("kind", "WS").upper() != "WS":
        raise ValueError("Only WS network kind is supported in this driver version.")
    ws = network.get("ws", {})
    k = int(ws.get("k", 6))
    p = float(ws.get("p", 0.2))
    # Prefer pre-generated library if available (unless disabled via config)
    lib_path = network.get("library_path")
    if lib_path and os.path.exists(lib_path):
        data = np.load(lib_path)
        keys = set(data.files)
        # CSR library format
        if {"indptr_all", "indices_all", "indptr_ptr", "indices_ptr"}.issubset(keys):
            indptr_all = data["indptr_all"]
            indices_all = data["indices_all"]
            indptr_ptr = data["indptr_ptr"]
            indices_ptr = data["indices_ptr"]
            if "n_agents" in keys:
                n_lib = int(data["n_agents"]) if data["n_agents"].shape == () else int(data["n_agents"][()])
                if n_lib != n:
                    raise ValueError(f"WS library n_agents={n_lib} does not match model n_agents={n}")
            n_graphs = int(len(indptr_ptr) - 1)
            rng = np.random.default_rng(seed)
            idx = int(rng.integers(0, n_graphs))
            a = int(indptr_ptr[idx])
            b = int(indptr_ptr[idx + 1])
            ai = int(indices_ptr[idx])
            bi = int(indices_ptr[idx + 1])
            indptr = indptr_all[a:b]
            indices = indices_all[ai:bi]
            if (indptr.shape[0] - 1) != n:
                raise ValueError(f"WS library graph {idx} has n={(indptr.shape[0] - 1)} but model expects n={n}.")
            warnings.warn(
                f"WS library '{lib_path}' (CSR format) in use: config ws k={k}, p={p} are ignored; "
                f"using stored graph {idx} as-is."
            )
            effective = {
                "source": "library_csr",
                "path": lib_path,
                "graph_index": idx,
                "mean_degree": float(indices.size) / float(n),
            }
            return indptr.astype(np.int64, copy=False), indices.astype(np.int64, copy=False), effective
        # Seed library format
        elif {"seeds", "n", "k", "p"}.issubset(keys):
            seeds = data["seeds"]
            n_lib = int(data["n"]) if data["n"].shape == () else int(data["n"][()])
            if n_lib != n:
                raise ValueError(f"WS seed library n={n_lib} does not match model n_agents={n}")
            k_lib = int(data["k"]) if data["k"].shape == () else int(data["k"][()])
            p_lib = float(data["p"]) if data["p"].shape == () else float(data["p"][()])
            # Library params override config; warn loudly on mismatch.
            if (k_lib != k) or (abs(p_lib - p) > 1e-12):
                warnings.warn(
                    f"WS seed library '{lib_path}' k={k_lib}, p={p_lib} override config ws k={k}, p={p}."
                )
                k, p = k_lib, p_lib
            n_graphs = int(seeds.shape[0])
            rng = np.random.default_rng(seed)
            idx = int(rng.integers(0, n_graphs))
            ws_seed = int(seeds[idx])
            g = nx.watts_strogatz_graph(n, k, p, seed=ws_seed)
            indptr, indices = c.graph_to_csr(g, n)
            effective = {
                "source": "library_seed",
                "path": lib_path,
                "graph_index": idx,
                "ws_seed": ws_seed,
                "k": int(k),
                "p": float(p),
            }
            return indptr, indices, effective
        else:
            raise ValueError("Unrecognized WS library format in npz file.")
    # Fallback: generate on-the-fly
    g = nx.watts_strogatz_graph(n, k, p, seed=seed)
    indptr, indices = c.graph_to_csr(g, n)
    effective = {"source": "generated", "k": int(k), "p": float(p), "ws_seed": int(seed)}
    return indptr, indices, effective


def _build_sim_config(cfg: Dict[str, Any]):
    c = _get_core()
    model = cfg["model"]
    rec = cfg["recording"]
    # Resolve per-run MA window based on this run's m and T
    n = int(model["n_agents"])
    m = int(model["m_dimensions"])
    T = int(model["timesteps"])  # ensured resolved before task creation
    mode = str(rec.get("ma_window_mode", "auto")).lower()
    ma_cycles_raw = rec.get("ma_window_cycles", "auto")
    if isinstance(ma_cycles_raw, str) and ma_cycles_raw.lower() == "auto":
        if mode == "legacy_pct":
            pct = float(rec.get("moving_avg_percentage", rec.get("moving_avg_pct", 0.01)))
            total_cycles = max(1, T // n)
            w_cyc = max(1, int(round(pct * total_cycles)))
        else:
            w_cyc = 10 * m
    else:
        w_cyc = max(1, int(ma_cycles_raw))

    return c.SimConfig(
        n_agents=n,
        m_dimensions=m,
        alpha=float(model["alpha"]),
        beta=float(model["beta"]),
        epsilon=float(model["epsilon"]),
        gamma=float(model["gamma"]),
        sigma=float(model["sigma"]),
        timesteps=T,
        save_history=bool(rec.get("save_history", False)),
        snapshot_every=int(rec.get("snapshot_every", 1000)),
        ma_window_cycles=int(w_cyc),
        ma_series=str(rec.get("ma_series", "final")),
        ma_downsample_every=int(rec.get("ma_downsample_every", 10)),
        mu_series=bool(rec.get("mu_series", False)),
        float_dtype=str(rec.get("float_dtype", "float32")),
    )


def _compose_run_name(model: Dict[str, Any], run_idx: int) -> str:
    parts = [
        f"N{int(model['n_agents'])}",
        f"M{int(model['m_dimensions'])}",
        f"eps{model['epsilon']}",
        f"g{model['gamma']}",
        f"i{run_idx:04d}",
    ]
    return "_".join(parts)


def _save_run(outdir: str, name: str, results: Dict[str, np.ndarray], meta: Dict[str, Any]) -> None:
    run_dir = os.path.join(outdir, name)
    os.makedirs(run_dir, exist_ok=True)
    arrays_path = os.path.join(run_dir, "arrays.npz")
    np.savez_compressed(arrays_path, **results)
    meta_path = os.path.join(run_dir, "meta.yaml")
    with open(meta_path, "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)


def _run_single_task(task: Dict[str, Any]) -> Dict[str, Any]:
    model: Dict[str, Any] = task["model"]
    recording: Dict[str, Any] = task["recording"]
    network: Dict[str, Any] = task["network"]
    outdir: str = task["outdir"]
    run_idx: int = task["run_idx"]
    master_seed: int = task["master_seed"]
    run_seed: int = task["run_seed"]
    graph_seed: int = task["graph_seed"]

    indptr, indices, network_effective = _make_graph(model, network, graph_seed)

    sim_cfg = _build_sim_config({"model": model, "recording": recording})

    dtype = np.float32 if str(sim_cfg.float_dtype).lower() == "float32" else np.float64
    c = _get_core()
    # Deterministic initialization RNG derived from run_seed
    init_seed = int(run_seed ^ 0xDEC0DE01)
    init_rng = np.random.default_rng(init_seed)
    init = c.init_states_beta(
        sim_cfg.n_agents,
        sim_cfg.m_dimensions,
        alpha=float(model.get("init_beta", {}).get("alpha", 5.0)),
        beta=float(model.get("init_beta", {}).get("beta", 5.0)),
        dtype=dtype,
        rng=init_rng,
    )
    state = init.copy()

    # Cycle-based MA buffers
    w_cyc = int(sim_cfg.ma_window_cycles)
    ma_ring = np.zeros((w_cyc, sim_cfg.n_agents, sim_cfg.m_dimensions), dtype=dtype)
    ma_runsum = np.zeros((sim_cfg.n_agents, sim_cfg.m_dimensions), dtype=dtype)
    ma_ptr = 0
    cyc_count = 0

    # Snapshots
    snaps = None
    si_arr = np.zeros(1, dtype=np.int64)
    if sim_cfg.save_history and sim_cfg.snapshot_every > 0:
        n_snaps = (sim_cfg.timesteps + sim_cfg.snapshot_every - 1) // sim_cfg.snapshot_every
        snaps = np.empty((n_snaps, sim_cfg.n_agents, sim_cfg.m_dimensions), dtype=dtype)
    else:
        snaps = np.empty((0, 0, 0), dtype=dtype)

    # Optional per-cycle mu series
    total_cycles = int(sim_cfg.timesteps) // int(sim_cfg.n_agents)
    keep_mu_series = bool(sim_cfg.mu_series) and total_cycles > 0
    mu_series = np.empty((total_cycles, sim_cfg.m_dimensions), dtype=dtype) if keep_mu_series else np.empty((0, 0), dtype=dtype)
    mu_idx = 0

    # Optional per-cycle MA series (per-agent)
    ms_mode = str(sim_cfg.ma_series).lower()
    keep_ma_series = ms_mode in ("full", "downsampled") and total_cycles > 0
    ma_stride = 1 if ms_mode == "full" else int(sim_cfg.ma_downsample_every)
    if keep_ma_series:
        kept_cycles = (total_cycles + ma_stride - 1) // ma_stride
        ma_series = np.empty((kept_cycles, sim_cfg.n_agents, sim_cfg.m_dimensions), dtype=dtype)
    else:
        ma_series = np.empty((0, 0, 0), dtype=dtype)
    ma_idx = 0

    run_name = _compose_run_name(model, run_idx)

    # Simulation RNG stream, independent of initialization
    rng = np.random.default_rng(run_seed)
    T = int(sim_cfg.timesteps)
    chunk = int(recording.get("metrics_chunk_rows", 200000))
    show_run_progress = bool(task.get("show_run_progress", False))
    if show_run_progress:
        _print_progress(f"Run {run_idx} steps", 0, T)
    for t0 in range(0, T, chunk):
        L = min(chunk, T - t0)
        # Random streams per chunk
        senders = rng.integers(0, sim_cfg.n_agents, size=L, dtype=np.int64)
        u_nei = rng.random(L)
        u_dim = rng.random(L)
        u_acc = rng.random(L)
        u_fb = rng.random(L)
        ma_ptr, cyc_count, mu_idx, ma_idx = c.simulate_chunk_njit(
            state,
            indptr,
            indices,
            senders,
            u_nei,
            u_dim,
            u_acc,
            u_fb,
            float(sim_cfg.alpha),
            float(sim_cfg.beta),
            float(sim_cfg.epsilon),
            float(sim_cfg.gamma),
            float(sim_cfg.sigma),
            int(sim_cfg.n_agents),
            bool(sim_cfg.save_history),
            int(sim_cfg.snapshot_every),
            snaps,
            si_arr,
            ma_ring,
            ma_runsum,
            int(w_cyc),
            int(ma_ptr),
            int(cyc_count),
            bool(keep_mu_series),
            mu_series,
            int(mu_idx),
            bool(keep_ma_series),
            ma_series,
            int(ma_stride),
            int(ma_idx),
            int(t0),
        )
        if show_run_progress:
            _print_progress(f"Run {run_idx} steps", min(t0 + L, T), T)

    results = {
        "final_state": state,
    }
    if bool(recording.get("save_initial_state", True)):
        results["initial_state"] = init
    # Final per-agent, per-dimension moving average over last w_cyc cycles
    denom = float(min(cyc_count, w_cyc)) if w_cyc > 0 else 1.0
    if denom <= 0:
        MA_final = np.zeros_like(ma_runsum)
    else:
        MA_final = (ma_runsum / denom).astype(dtype, copy=False)
    results["MA_final"] = MA_final
    if keep_mu_series:
        results["mu_series"] = mu_series
    if keep_ma_series:
        results["ma_series"] = ma_series[:ma_idx]
    if snaps.size != 0:
        results["snapshots"] = snaps[: si_arr[0]]

    # Ensure meta records the resolved MA window cycles for this run
    rec_meta = dict(recording)
    rec_meta["ma_window_cycles"] = int(w_cyc)

    meta = {
        "model": model,
        "recording": rec_meta,
        "seeds": {
            "master_seed": int(master_seed),
            "run_seed": int(run_seed),
            "graph_seed": int(graph_seed),
            "init_seed": int(init_seed),
        },
        "network": {**network, "effective": network_effective},
    }

    _save_run(outdir, run_name, results, meta)

    return {
        "name": run_name,
        "dir": os.path.join(outdir, run_name),
        "model": model,
        "seeds": meta["seeds"],
    }


def run_from_config(cfg_path: str = "config.yaml") -> None:
    cfg_raw = _load_yaml(cfg_path)
    cfg = _resolve_config(cfg_raw)
    # Resolve base directory for relative paths to the config file location
    cfg_abs_path = os.path.abspath(cfg_path)
    cfg_dir = os.path.dirname(cfg_abs_path)
    sweep = cfg.get("sweep", {})
    run_cfg = cfg.get("run", {})
    recording = cfg.get("recording", {})

    disable_cache = bool(run_cfg.get("disable_cache", False)) or (str(os.environ.get("CG_DISABLE_CACHE", "0")) == "1")

    outdir_raw = str(recording.get("outdir", "results"))
    outdir_exp = os.path.expandvars(os.path.expanduser(outdir_raw))
    outdir = outdir_exp if os.path.isabs(outdir_exp) else os.path.abspath(os.path.join(cfg_dir, outdir_exp))
    os.makedirs(outdir, exist_ok=True)

    network_cfg = cfg.get("network", {})
    lib_path = network_cfg.get("library_path")
    if lib_path:
        lib_path_exp = os.path.expandvars(os.path.expanduser(str(lib_path)))
        network_cfg["library_path"] = lib_path_exp if os.path.isabs(lib_path_exp) else os.path.abspath(os.path.join(cfg_dir, lib_path_exp))
        cfg["network"] = network_cfg

    # If caching disabled, bypass network libraries
    if disable_cache:
        cfg_network = dict(cfg.get("network", {}))
        if "library_path" in cfg_network:
            cfg_network["library_path"] = None
        cfg["network"] = cfg_network

    # Configure Numba cache behavior before importing core
    temp_numba_cache_dir = None
    if disable_cache:
        os.environ["NUMBA_FORCE_RECOMPILE"] = "1"
        temp_numba_cache_dir = tempfile.mkdtemp(prefix="numba_cache_")
        os.environ["NUMBA_CACHE_DIR"] = temp_numba_cache_dir

    # Lazy import core after setting env so decorators pick up cache settings
    global core
    if core is None:
        import core as _core
        core = _core

    ms = run_cfg.get("master_seed", "auto")
    if isinstance(ms, str) and ms.lower() == "auto":
        master_seed = int(np.random.SeedSequence().entropy)
    else:
        master_seed = int(ms)
    root_ss = np.random.SeedSequence(master_seed)

    model_keys = list(cfg["model"].keys())
    combos = _expand_sweep(sweep, model_keys)

    repeats = int(run_cfg.get("repeats", 1))
    tasks: List[Dict[str, Any]] = []
    for combo in combos:
        model = dict(cfg["model"])
        model.update(combo)
        # Re-resolve derived params if m changed
        c = _get_core()
        model["sigma"] = c.resolve_sigma(model.get("sigma", cfg["model"]["sigma"]), int(model["m_dimensions"]))
        model["timesteps"] = c.resolve_timesteps(model.get("timesteps", cfg["model"]["timesteps"]), int(model["m_dimensions"]))
        for rep in range(repeats):
            tasks.append({
                "model": model,
                "recording": cfg["recording"],
                "network": cfg.get("network", {}),
                "outdir": outdir,
            })

    # Two seed sequences per task to decouple run and graph randomness
    seeds = root_ss.spawn(2 * len(tasks))
    for idx, task in enumerate(tasks):
        ss_run = seeds[2 * idx]
        ss_graph = seeds[2 * idx + 1]
        run_seed = int(np.random.Generator(np.random.PCG64(ss_run)).integers(0, 2**32 - 1))
        graph_seed = int(np.random.Generator(np.random.PCG64(ss_graph)).integers(0, 2**32 - 1))
        task.update({
            "run_idx": idx,
            "master_seed": master_seed,
            "run_seed": run_seed,
            "graph_seed": graph_seed,
        })

    n_workers = int(run_cfg.get("n_workers", 1))
    total_tasks = len(tasks)
    # Only show per-run progress in single-worker mode to avoid interleaved output
    for t in tasks:
        t["show_run_progress"] = (n_workers == 1)
    if n_workers > 1:
        from multiprocessing import Pool
        with Pool(processes=n_workers) as pool:
            results_list = []
            completed = 0
            _print_progress("Runs", completed, total_tasks)
            for res in pool.imap_unordered(_run_single_task, tasks):
                results_list.append(res)
                completed += 1
                _print_progress("Runs", completed, total_tasks)
    else:
        results_list = []
        completed = 0
        _print_progress("Runs", completed, total_tasks)
        for t in tasks:
            results_list.append(_run_single_task(t))
            completed += 1
            _print_progress("Runs", completed, total_tasks)

    manifest: Dict[str, Any] = {
        "master_seed": master_seed,
        "runs": results_list,
        "cfg_path": cfg_path,
    }
    with open(os.path.join(outdir, "sweep_manifest.yaml"), "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    print(f"Wrote to {outdir}")

    if temp_numba_cache_dir is not None:
        try:
            shutil.rmtree(temp_numba_cache_dir, ignore_errors=True)
        except Exception:
            pass


if __name__ == "__main__":
    run_from_config()
