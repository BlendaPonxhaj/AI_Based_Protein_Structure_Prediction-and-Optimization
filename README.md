
# Protein Structure Prediction and Optimization

A comparative analysis of exact, heuristic and hybrid
optimization algorithms for protein folding using the
two-dimensional Hydrophobic-Polar (HP) model.

## Overview

The objective of this project is to find valid protein
conformations that minimize energy by maximizing
non-consecutive hydrophobic contacts.

The project compares three optimization methods:

- Branch and Bound
- Beam Search
- Hybrid Search (Beam Search + REMC)

All optimization algorithms are implemented in pure Python,
without external optimization engines.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Running the Application

```bash
python -m streamlit run app.py
```

## Protein Representation

The Hydrophobic-Polar model represents amino acids
using two categories:

- H: Hydrophobic residues
- P: Polar residues

Each residue occupies a position on a two-dimensional
square lattice.

A valid protein structure must satisfy:

- No overlapping residues.
- Consecutive residues must occupy adjacent positions.

## Energy Function

The energy of a protein conformation is defined as:

$$
E(S) = -ε · C_HH(S)
$$

- C_HH(S): number of non-consecutive hydrophobic contacts.
- ε: configurable positive interaction strength (default: 1.0).

The interaction strength scales the reported energy without
changing the optimization objective or normalized search dynamics.

Minimizing energy is equivalent to maximizing H-H contacts.

## Algorithms

### Branch and Bound

An exact search method based on depth-first search,
backtracking and mathematical pruning.

It eliminates branches that cannot improve the current
best solution.

Optimality is guaranteed when the search is completed
or the mathematical upper bound is reached.

### Beam Search

A heuristic search method that retains a limited number
of promising partial conformations at each construction level.

Candidates are ranked according to their accumulated
hydrophobic contacts.

The beam width controls the trade-off between computational
cost and solution quality.

### Hybrid Search

Combines constructive search with local refinement.

The constructive phase uses:

- Beam Search
- Forward and reverse search restarts
- Anchored Beam Search for eligible sequences

The refinement phase uses Replica Exchange Monte Carlo
(REMC) with pivot rotations to explore alternative
protein conformations.

The best valid structure found during the search is retained.

## Mathematical Upper Bound

A MINWALK-inspired upper bound estimates the maximum
possible number of hydrophobic contacts.

It is used for early termination and solution quality
evaluation.

Only the mathematical upper bound is implemented,
not the complete MINWALK algorithm.

## Algorithm Architecture

```mermaid
flowchart TD
    A[Protein Sequence] --> B[HP Model + Upper Bound]
    B --> C[Branch and Bound]
    B --> D[Beam Search]
    B --> E[Hybrid: Beam + REMC]
    C --> F[Result Comparison]
    D --> F
    E --> F
```

## Complexity Analysis

| Algorithm | Time Complexity | Auxiliary Space |
|---|---|---|
| Branch and Bound | O(3^n) | O(n) |
| Beam Search | O(Bn² + nB log B) | O(Bn) |
| Hybrid | O(R(Bn² + nB log B) + Tn) | O((B + K)n) |

Where:

- n: protein sequence length
- B: beam width
- R: number of constructive search passes
- T: number of local transformation attempts
- K: number of replicas

The bounds assume average constant-time hash-table
operations and a bounded number of retained seed structures.

Actual execution is limited by the configured time budget.


## Experimental Evaluation

Rather than evaluating only the final energy, this project
investigates the trade-off between solution quality,
computational cost and search efficiency.

The experimental setup consists of:

- 11 literature benchmark sequences
- 18 synthetic sequences
- Protein lengths up to 200 residues
- 10 seeds per sequence
- 2-second time budget
- Beam width of 300
- 870 independent executions

### Benchmark Data

All experimental results are preserved to support
transparency and reproducibility.

| Dataset | Description |
|---|---|
| [Detailed Results](results/final/2s_10seeds_w300/detailed.csv) | Individual execution measurements |
| [Performance Summary](results/final/2s_10seeds_w300/summary.csv) | Aggregated algorithm performance |
| [Scalability Analysis](results/final/2s_10seeds_w300/by_length.csv) | Performance across sequence lengths |
| [Convergence History](results/final/2s_10seeds_w300/convergence.csv) | Solution improvement over time |

### Reproducing the Experiment

```bash
python -m experiments.benchmark --seconds 2 --repeats 10 --width 300
```

The results can also be explored interactively through
the Streamlit application.


## Documentation

[Academic Project Report](docs/ProteinOptimization.pdf)