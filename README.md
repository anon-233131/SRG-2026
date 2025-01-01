# Agent-Based Opinion Dynamics Simulation

A high-performance Python framework for simulating opinion dynamics and information diffusion on social networks using agent-based modeling.

## Overview

This simulation framework models how opinions, beliefs, or information spread through a population of agents connected by a social network. Each agent maintains multi-dimensional opinion states that evolve through pairwise interactions, with parameters controlling influence susceptibility, rationality, and feedback mechanisms.

## Model Mechanics

### Agent States
- Each agent has a state vector in `[-1, 1]^m` where `m` is the number of distinct pieces of information available.
- Initial states drawn from Beta distribution mapped to `[-1, 1]`

### Interaction Process
1. **Sender Selection**: A random agent (sender) is chosen
2. **Dimension Selection**: Sender chooses a piece of information based on their current beliefs
3. **Neighbor Selection**: Random neighbor (receiver) is selected from sender's network connections
4. **Acceptance Decision**: Receiver accepts/rejects based on their current belief.
5. **State Updates**: 
   - Sender updates the communicated information based on feedback (acceptance/rejection, or `gamma` when no feedback is received)
   - Receiver updates the communicated information toward +1, only if accepted
   - All uncommunicated information decays toward -1 (rejection), regardless of acceptance

### Key Parameters
- `alpha`: Susceptibility to influence
- `beta`: Rationality parameter (affects selection and acceptance probabilities)
- `epsilon`: Probability of no feedback 
- `gamma`: Value used when no feedback is received
- `sigma`: Decay rate pulling the receiver's uncommunicated information toward -1

## Installation

### Requirements
- Python 3.8+
- NumPy
- NetworkX
- PyYAML
- Numba (for performance acceleration)

### Setup
```bash
pip install numpy networkx pyyaml numba
```

## Usage

### Basic Usage
```bash
python driver.py
```

This runs the simulation using parameters from `config.yaml`.

### Configuration

Edit `config.yaml` to customize simulation parameters:

```yaml
model:
  n_agents: 500           # Number of agents
  m_dimensions: 16        # Information dimensions
  alpha: 0.2             # Influence susceptibility
  beta: 5.0              # Rationality parameter
  epsilon: 0.1           # No feedback probability
  gamma: -1.0            # No feedback value
  sigma: auto            # Decay rate (auto = 1/(10*m))
  timesteps: auto        # Simulation length (auto = m*500000)

network:
  kind: WS               # Watts-Strogatz network
  ws:
    k: 6                 # Mean degree
    p: 0.2               # Rewiring probability

recording:
  save_history: false    # Save full state history
  snapshot_every: 1000   # Snapshot interval
  ma_window_cycles: auto # Moving average window
  outdir: ~/results      # Output directory
```

### Parameter Sweeps

Configure parameter sweeps in the `sweep` section:

```yaml
sweep:
  m_dimensions: [2, 4, 8, 16]
  epsilon: [0.1, 0.3, 0.5]
  alpha: 
    type: range
    start: 0.1
    stop: 0.5
    step: 0.1
```

### Parallel Execution
```yaml
run:
  repeats: 100          # Independent runs per parameter set
  n_workers: 8          # Parallel processes
  master_seed: 1234     # Reproducibility seed
```

## Output Structure

Results are saved in the specified output directory with the following structure:

```
output_directory/
├── sweep_manifest.yaml              # Run metadata and index
├── N500_M16_eps0.1_g-1.0_i0000/    # Individual run directories
│   ├── arrays.npz                   # Simulation data arrays
│   └── meta.yaml                    # Run configuration and seeds
└── ...
```

### Output Arrays
- `final_state`: Final states of all agents
- `initial_state`: Initial states (if enabled)
- `MA_final`: Moving average of final states over specified window
- `snapshots`: State snapshots at specified intervals (if enabled)
- `mu_series`: Population mean over time (if enabled)
- `ma_series`: Moving average time series (if enabled)

## File Structure

- `driver.py`: Main execution engine and configuration handling
- `core.py`: Simulation algorithms and data structures  
- `config.yaml`: Default configuration file
- `.idea/`: IDE configuration files (can be ignored)