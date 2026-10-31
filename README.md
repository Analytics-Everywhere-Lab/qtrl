# Variational Quantum Rainbow Deep Q-Network (VQR-DQN)

[![Paper](https://img.shields.io/badge/Paper-ACM_SAC_'26-blue)](https://doi.org/10.1145/3748522.3779769)
[![Framework](https://img.shields.io/badge/Framework-Cirq_%7C_TensorFlow_Quantum-orange)](https://github.com/tensorflow/quantum)
[![Python](https://img.shields.io/badge/Python-3.8%2B-brightgreen)](https://python.org)

Official implementation of the paper:  
**"Variational Quantum Rainbow Deep Q-Network for Optimizing Resource Allocation Problem"**  
*Truong Thanh Hung Nguyen, Truong Thinh Nguyen, and Hung Cao*  
*The 41st ACM/SIGAPP Symposium on Applied Computing (SAC '26), March 23–27, 2026, Thessaloniki, Greece.*  
DOI: [10.1145/3748522.3779769](https://doi.org/10.1145/3748522.3779769)

---

## Overview

Resource allocation is an NP-hard combinatorial optimization problem where classical deep reinforcement learning (DRL) often suffers from limited representational capacity in large state-action spaces. 

**VQR-DQN** bridges this gap by combining **Ring-topology Variational Quantum Circuits (VQCs)** with the **Rainbow DQN** framework to solve the **Human Resource Allocation Problem (HRAP)**. By exploiting quantum superposition and ring entanglement alongside Rainbow's sample-efficient learning mechanisms, VQR-DQN achieves up to **26.8% makespan reduction** over baseline methods.

```
State s ──► [ Noisy Dense (Classical) ] ──► [ Dense Encoding ] 
                                                   │
                                                   ▼
                                         [ Ring-Topology VQC ]
                                         (Hadamard + Rx/Rz + Ring CNOT)
                                                   │
                                                   ▼ Pauli-Z Expectation
State s ─────────────── Concatenate ◄──────────────┘
                             │
                             ▼
                 [ Noisy Post-Dense Layer ]
                             │
            ┌────────────────┴────────────────┐
            ▼                                 ▼
   [ Value Stream V(s) ]           [ Advantage Stream A(s, a) ]
            └────────────────┬────────────────┘
                             ▼
           [ Dueling Distributional Head (C51) ]
                             ▼
                     p(s, a) over 51 Atoms
```

---

## Key Features

- **Quantum Feature Extraction**: Multi-layer VQC using Cirq and TensorFlow Quantum with $R_X(\theta)$, $R_Z(\theta)$ rotations and **Ring-topology CNOT** entangling gates, measured via Pauli-$Z$ expectation values.
- **Rainbow DQN Integration**:
  - **Dueling Distributional Q-Learning (C51)**: Models return distributions across 51 discrete atoms with separated value and advantage streams.
  - **Noisy Dense Layers**: Factorized Gaussian parameter noise for adaptive exploration without relying on hand-tuned $\epsilon$-greedy schedules.
  - **Prioritized Experience Replay (PER)**: Proportional sampling prioritizing transitions with higher TD-errors.
  - **$n$-Step Returns**: Multi-step bootstrapping ($n=3$) for richer, forward-looking reward signals.
  - **Double DQN (DDQN)**: Decouples action selection from evaluation to mitigate value overestimation.
- **HRAP Environment**: Discrete event simulation modeling officer capability matrices, event schedules, and transit distance matrices.

---

## Repository Structure

```text
├── env.py               # HRAP environment (Officers, Events, and discrete simulation step logic)
├── qt.py                # VQR-DQN agent (TensorFlow Quantum, Ring VQC, PER, NoisyDense, C51 Dueling)
├── rainbow.py           # Classical Rainbow DQN baseline implementation
├── random_algorithm.py  # Uniform random allocation baseline
└── quantum_viz.ipynb    # Quantum circuit builder, SVG visualization, and LaTeX/Qcircuit export
```

---

## Installation

### Prerequisites
- Python 3.8 – 3.10
- Recommended: Linux / macOS with an isolated Conda or virtual environment

```bash
git clone https://github.com/Analytics-Everywhere-Lab/qtrl.git
cd qtrl
```

### Dependencies
Install core requirements:
```bash
pip install tensorflow==2.11.0 tensorflow-quantum cirq sympy numpy tqdm
```

---

## Quickstart

### 1. Train VQR-DQN (Quantum Rainbow)
```bash
python qt.py
```
Configurable parameters in `qt.py`:
- `n_qubits`: Number of qubits in the VQC (default: `16`)
- `n_layers_q`: Number of parameterized circuit layers (default: `3`)
- `num_atoms`: Distributional support points (default: `51`)
- `n_step`: Multi-step return horizon (default: `3`)

### 2. Train Classical Rainbow DQN Baseline
```bash
python rainbow.py
```

### 3. Evaluate Random Baseline
```bash
python random_algorithm.py
```

### 4. Visualize the Quantum Circuit
Launch Jupyter Notebook to inspect and render the circuit ansatz:
```bash
jupyter notebook quantum_viz.ipynb
```

---

## Experimental Results

Evaluated over 200 test episodes across 4 benchmark configurations (makespan reduction vs. random baseline):

| Configuration | Action Space (\|A\|) | Baseline (Random) | DDQN | Rainbow DQN | VQR-DQN (Ours) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3O-2T-2E** (3 officers, 2 tasks, 2 events) | 3⁴ = 81 | -0.5225 | -0.4539 (+13.1%) | -0.4189 (+19.8%) | **-0.3823 (+26.8%)** |
| **4O-3T-2E** (4 officers, 3 tasks, 2 events) | 4⁶ = 4,096 | -0.3689 | -0.3132 (+15.1%) | -0.2957 (+19.8%) | **-0.2815 (+23.7%)** |
| **4O-3T-3E** (4 officers, 3 tasks, 3 events) | 4⁹ = 262,144 | -0.3316 | -0.3032 (+8.6%) | -0.3012 (+9.2%) | **-0.2872 (+13.4%)** |
| **5O-4T-4E** (5 officers, 4 tasks, 4 events) | 5¹⁶ ≈ 1.53 × 10¹¹ | -0.2488 | -0.2366 (+4.9%) | -0.2309 (+7.2%) | **-0.2236 (+10.1%)** |

### Topology Comparison (3O-2T-2E, \|A\| = 3⁴)

| Topology | Average Reward | Normalized Makespan Reduction | Characteristics |
| :--- | :---: | :---: | :--- |
| **Ring (Ours)** | **-0.3823** | **+26.8%** | Highest expressibility & global entanglement reach |
| **All-to-All** | -0.4103 | +21.5% | High entanglement, higher gate overhead |
| **Linear** | -0.4249 | +18.7% | Nearest-neighbor 1D entanglement chain |
| **Star** | -0.4514 | +13.6% | Centralized hub-mediated entanglement |

---

## Citation

If you use this code or paper in your research, please cite:

```bibtex
@inproceedings{nguyen2026variational,
  author    = {Nguyen, Truong Thanh Hung and Nguyen, Truong Thinh and Cao, Hung},
  title     = {Variational Quantum Rainbow Deep Q-Network for Optimizing Resource Allocation Problem},
  booktitle = {Proceedings of the 41st ACM/SIGAPP Symposium on Applied Computing (SAC '26)},
  year      = {2026},
  month     = {March},
  address   = {Thessaloniki, Greece},
  publisher = {ACM},
  doi       = {10.1145/3748522.3779769}
}
```

---

## License

This project is licensed under the [Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (CC BY-NC-ND 4.0)](https://creativecommons.org/licenses/by-nc-nd/4.0/).
