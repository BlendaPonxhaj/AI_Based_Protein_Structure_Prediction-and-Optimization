
# AI-Based Protein Structure Prediction and Optimization

**Author:** Blenda Ponxhaj  
**University:** University of Prishtina – FIEK  
**Course:** Design and Analysis of Algorithms

## Overview

This project investigates protein folding as a combinatorial 
optimization problem using the **2D Hydrophobic-Polar (HP) model**.

It implements and compares three algorithmic approaches:

- Branch and Bound
- Beam Search
- Hybrid Optimization with Replica Exchange Monte Carlo (REMC)

The main objective is to improve solution quality while reducing 
the search space and computational cost.

The application is developed in Python, with C++ accelerating 
Beam Search and Numba accelerating local optimization. Streamlit 
provides interactive visualization and performance comparison.

## Installation

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install numpy numba
```

Compile the C++ Beam Search engine on Windows using MinGW-w64:

```powershell
g++ -O3 -std=c++17 -shared -static -static-libgcc -static-libstdc++ src/algorithms/beam_cpp.cpp -o src/algorithms/native_beam.dll
```

For Linux:

```bash
g++ -O3 -std=c++17 -shared -fPIC src/algorithms/beam_cpp.cpp -o src/algorithms/native_beam.so
```

Start the application:

```bash
python -m streamlit run app.py
```

## Protein Representation

The HP model represents amino acids using two categories:

| Symbol | Description |
|--------|-------------|
| H | Hydrophobic residue |
| P | Polar residue |

Each residue occupies a position on a two-dimensional square lattice.

A valid protein conformation must satisfy two conditions:

- No two residues can occupy the same position.
- Consecutive residues must remain adjacent.

The resulting structure is represented as a self-avoiding walk.

The application supports standard amino acid sequences and HP 
sequences containing between 3 and 200 residues.

## Energy Function

The objective is to maximize the number of non-consecutive 
hydrophobic contacts, or equivalently minimize the energy:

```math
E(S) = -\varepsilon C_{HH}(S)
```

Where:

- S represents a valid protein structure.
- C_HH represents the number of non-consecutive H-H contacts.
- ε represents the interaction strength, with a default value of 1.

A lower energy corresponds to a better solution.

## Implemented Algorithms

| Algorithm | Approach | Implementation |
|-----------|----------|----------------|
| Branch and Bound | Exact search | Python |
| Beam Search | Constructive heuristic | C++ |
| Hybrid REMC | Constructive and probabilistic optimization | Python, C++, Numba |

### Branch and Bound

An exact algorithm based on depth-first search and backtracking.

Mathematical bounds eliminate branches that cannot improve 
the best known solution.

The algorithm can certify optimality when the search is exhausted 
or the mathematical upper bound is reached.

### Beam Search

A constructive heuristic that retains a limited number of 
promising partial structures at each construction level.

The number of retained candidates is controlled by the beam width.

Candidate ranking combines:

- Hydrophobic contact score.
- Hydrophobic compactness.
- Randomized ranking (jitter).

The C++ implementation uses compact arrays and an occupancy grid 
to reduce memory allocation and collision-detection overhead.

### Hybrid Optimization

The hybrid algorithm combines:

- Forward and Reverse Beam Search.
- Anchored Beam Search.
- Variable Beam Width.
- Replica Exchange Monte Carlo.

Constructive search generates diverse initial structures, which 
are subsequently improved through probabilistic local optimization.


## Algorithm Architecture

```mermaid
flowchart TD
    A[Protein Sequence] --> B[HP Model + Upper Bound]
    B --> C[Branch and Bound]
    B --> D[Beam Search]
    B --> E[Hybrid REMC]
    C --> F[Results and Comparison]
    D --> F
    E --> F
```

Branch and Bound runs in Python, Beam Search is accelerated
using C++, and the hybrid approach combines constructive
search with Numba-accelerated REMC.


## Replica Exchange Monte Carlo

REMC maintains 16 replicas associated with different temperatures, 
geometrically distributed between 0.25 and 2.80.

Low-temperature replicas focus on refining promising structures, 
while high-temperature replicas encourage exploration.

Local transformations include:

| Transformation | Probability |
|----------------|-------------|
| Pivot Moves | 20% |
| Pull Moves | 65% |
| Corner Flips | 15% |

Unlike greedy local search, REMC can temporarily accept worse 
solutions to escape local optima.

The Metropolis acceptance probability is:

```math
P_{\text{accept}} = \min(1,e^{\Delta C/T})
```

Neighboring replicas can exchange their structures according to:

```math
P_{\text{exchange}} =
\min(1,e^{(1/T_i-1/T_j)(C_j-C_i)})
```

The best valid structure discovered across all replicas is 
preserved throughout the optimization process.

## Search-Space Reduction

The implementation uses several optimization techniques:

| Technique | Purpose |
|-----------|---------|
| Symmetry Reduction | Eliminates equivalent configurations |
| Mathematical Pruning | Rejects non-promising branches |
| Collision Detection | Prevents overlapping residues |
| Beam Width Limitation | Controls the number of candidates |
| Occupancy Grid | Reduces position lookup overhead |
| Hydrophobic Compactness | Favors compact H-residue configurations |
| Random Jitter | Introduces candidate diversity |
| Multi-start Search | Generates alternative initial structures |
| Replica Exchange | Helps escape local optima |
| Mathematical Upper Bound | Enables early termination |

The project uses a MINWALK-inspired upper bound to estimate 
the maximum possible number of hydrophobic contacts.

Reaching this bound certifies an optimal solution within the HP model.

## Computational Complexity

| Algorithm | Time Complexity | Auxiliary Space |
|-----------|-----------------|-----------------|
| Branch and Bound | O(3^n) | O(n) |
| Beam Search | O(Bn² + nB log B) | O(Bn + n²) |
| Hybrid REMC | O(R(Bn² + nB log B) + Tn) | O((B + K + R)n + n²) |

Where:

- n — Protein length.
- B — Beam width.
- R — Number of constructive search passes.
- T — Number of local optimization attempts.
- K — Number of REMC replicas.

The hybrid estimates include retained initial structures.
Anchored Beam Search contributes additional construction work.

C++ and Numba reduce practical execution overhead without 
changing the fundamental algorithmic complexity.

## Application

The Streamlit application provides:

- Interactive protein structure visualization.
- Configurable algorithm parameters.
- Energy and hydrophobic contact evaluation.
- Mathematical upper bounds and optimality certification.
- Execution time and memory measurements.
- Search-space reduction statistics.
- Local optimization and replica exchange statistics.
- Algorithm comparison and convergence graphs.
- Experimental benchmark results.

## Experimental Evaluation

The algorithms are evaluated using literature benchmark sequences 
and synthetic protein sequences of different lengths and hydrophobic 
compositions.

| Parameter | Value |
|-----------|-------|
| Literature sequences | 11 |
| Synthetic sequences | 18 |
| Algorithms | 3 |
| Seeds per sequence | 10 |
| Time budget | 3 seconds |
| Beam width | 300 |
| REMC replicas | 16 |
| Total executions | 870 |

The evaluation compares solution quality, execution time, memory 
consumption, search-space reduction, convergence and scalability.

Reference ratios measure optimization quality against literature 
contact scores, rather than biological prediction accuracy.

Run the benchmark:

```bash
python -m experiments.benchmark --seconds 3 --repeats 10 --width 300
```

The benchmark exports detailed results, aggregated summaries, 
scalability measurements and convergence history.

Runtime measurements exclude native-library loading and Numba 
warm-up. Peak process memory includes initialization overhead.

## Testing

Run the automated tests:

```bash
python -m pytest -q
```

Tests cover protein representation, structural validity, energy 
evaluation, mathematical bounds and algorithm correctness.

## Technologies

- Python
- C++17
- Numba
- NumPy
- ctypes
- Streamlit
- Pandas
- Matplotlib
- Graphviz
- pytest

## Documentation

The academic report provides detailed algorithm descriptions, 
mathematical formulations, pseudocode, complexity analysis 
and experimental evaluation.

[Academic Project Report](docs/ProteinOptimization.pdf)

## References

- [Mathematical Upper Bound for the HP Model](https://pubmed.ncbi.nlm.nih.gov/23899013/)
- [A Replica Exchange Monte Carlo Algorithm for Protein Folding in the HP Model](https://doi.org/10.1186/1471-2105-8-342)
