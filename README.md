
# AI-Based Protein Structure Prediction and Optimization

**Author:** Blenda Ponxhaj  
**University:** University of Prishtina – FIEK  
**Course:** Design and Analysis of Algorithms

## Project Overview

Protein folding is a challenging computational problem due to
the exponential growth of possible protein conformations.

This project implements and compares three algorithmic
approaches for finding high-quality protein structures
using the two-dimensional Hydrophobic-Polar (HP) model:

- Branch and Bound
- Beam Search
- Hybrid Optimization with Replica Exchange Monte Carlo (REMC)

The main objective is to investigate the relationship between
solution quality, search-space reduction, computational
complexity and execution efficiency.

All optimization algorithms are implemented in pure Python,
without external protein-folding libraries or optimization engines.

## Installation and Execution

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

Run the automated tests:

```bash
python -m pytest -q
```

## Protein Representation

The Hydrophobic-Polar model classifies amino acids into
two categories:

| Symbol | Description |
|--------|-------------|
| H | Hydrophobic residue |
| P | Polar residue |

Each residue is represented by integer coordinates (x, y)
on a two-dimensional square lattice.

A valid protein structure must satisfy two conditions:

- No two residues may occupy the same position.
- Consecutive residues must remain adjacent.

The resulting structure is represented as a self-avoiding walk.

The application supports both standard amino acid sequences
and HP sequences, with lengths from 3 to 200 residues.

## Energy Function

The optimization objective is to maximize favorable
non-consecutive hydrophobic contacts.

The energy function is defined as:

```math
E(S)=-\varepsilon C_{HH}(S)
```

Where:

- S is a valid protein structure.
- C_HH(S) is the number of non-consecutive H-H contacts.
- ε is the positive interaction strength, with default value 1.

A more negative energy represents a better solution.

Invalid structures are rejected instead of receiving
a collision penalty.

The configurable interaction strength scales the reported
energy, while the algorithms operate in normalized
contact units.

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

All three algorithms use the same protein representation,
energy model and configurable execution budget.

## Implemented Algorithms

### 1. Branch and Bound

Branch and Bound is an exact search algorithm based on
Depth-First Search and backtracking.

The protein structure is constructed incrementally.
Branches that cannot improve the best known solution
are eliminated using mathematical bounds.

The implementation uses:

- Parity-based pruning.
- Symmetry reduction.
- Collision detection.
- Branch ordering by contact gain.
- Incremental contact evaluation.
- Trapped-chain detection.

The algorithm can certify optimality when the complete
search finishes or the mathematical upper bound is reached.

When the execution budget expires, it returns the best
valid structure found so far.

### 2. Beam Search

Beam Search is a heuristic constructive algorithm that
retains a limited number of promising partial structures
at each construction level.

The number of retained candidates is controlled by the
beam width B.

At each iteration, the algorithm:

1. Expands the retained partial structures.
2. Rejects invalid configurations.
3. Evaluates the contact scores.
4. Ranks candidates by their scores.
5. Retains at most B promising candidates.

Randomized tie-breaking provides additional diversity
between candidates with equal contact scores.

Beam Search reduces computational cost by avoiding
exhaustive exploration of the search space.

### 3. Hybrid Optimization

The hybrid algorithm combines constructive search with
Replica Exchange Monte Carlo.

Its main components are:

- Forward and reverse Beam Search.
- Anchored Beam Search.
- Pivot transformations.
- Replica Exchange Monte Carlo.

The constructive phase generates promising initial
structures, while REMC attempts to improve them through
probabilistic local optimization.

#### Forward and Reverse Beam Search

The protein is constructed in both sequence directions
through multiple search passes.

This introduces structural diversity and reduces
dependence on a single construction direction.

#### Anchored Beam Search

Anchored Beam Search constructs the protein from both
terminal regions toward the middle.

Candidates are evaluated using contact scores,
hydrophobic compactness and endpoint connectivity.

This strategy is applied selectively to suitable
sequences and provides alternative starting structures.

#### Replica Exchange Monte Carlo (REMC)

REMC maintains 16 candidate structures associated with
different temperatures.

Low-temperature replicas focus on exploitation, while
high-temperature replicas encourage exploration.

The temperatures are geometrically distributed
between 0.25 and 2.80.

Each replica explores new conformations through pivot
rotations of 90, 180 or 270 degrees.

Invalid transformations are rejected.

Unlike greedy Local Search, REMC can temporarily accept
worse solutions to escape local optima.

The Metropolis acceptance probability is:

```math
P_{\text{accept}}=\min(1,e^{\Delta C/T})
```

Where:

- ΔC is the difference between candidate and current contacts.
- T is the temperature of the replica.

Neighboring replicas can also exchange their structures
according to the probability:

```math
P_{\text{exchange}}=
\min(1,e^{(1/T_i-1/T_j)(C_j-C_i)})
```

Replica exchange combines exploration at higher
temperatures with refinement at lower temperatures.

The best structure discovered across all replicas
is preserved throughout the optimization process.

The replicas are processed sequentially in Python.

## Mathematical Upper Bound

The project implements a MINWALK-inspired upper bound
for the maximum possible number of H-H contacts.

Two complementary bounds are combined:

- Parity-based contact bound.
- Geometric contact bound.

```math
U=\min(U_{\text{parity}},U_{\text{geometry}})
```

The upper bound is used to evaluate solution quality
and terminate optimization when optimality is certified.

Reaching the upper bound guarantees an optimal solution
within the implemented HP model.

## Search-Space Reduction

Several optimization techniques are implemented to
reduce unnecessary exploration.

| Technique | Purpose |
|-----------|---------|
| Fixed initial direction | Removes equivalent rotations and translations |
| Reflection symmetry | Eliminates mirrored configurations |
| Mathematical pruning | Rejects branches unable to improve the best score |
| Collision detection | Rejects overlapping residues |
| Beam width limitation | Controls the number of retained states |
| Branch ordering | Prioritizes promising configurations |
| Incremental scoring | Avoids repeated full energy calculations |
| Global upper bound | Enables early termination |
| Multi-start search | Introduces diverse initial structures |
| REMC | Helps escape local optima |

Hash-based collections are used for efficient position
lookup and collision detection.

Mathematical pruning eliminates branches that cannot
improve the best solution, while beam truncation
performs heuristic candidate selection.

## Computational Complexity

Let:

- n = protein length
- B = maximum beam width
- R = number of constructive search passes
- T = number of local transformation attempts
- K = number of REMC replicas (16)

| Algorithm | Time Complexity | Auxiliary Space |
|-----------|-----------------|-----------------|
| Branch and Bound | O(3^n) | O(n) |
| Beam Search | O(Bn² + nB log B) | O(Bn) |
| Hybrid REMC | O(R(Bn² + nB log B) + Tn) | O((B + K)n) |

Branch and Bound has exponential worst-case complexity,
but mathematical pruning improves practical performance.

Beam Search limits the number of retained candidates,
reducing the computational cost of constructive search.

The hybrid approach combines multiple constructive
passes with local transformations requiring O(n)
work per attempt.

The analysis assumes average constant-time hash operations.

Actual execution is additionally restricted by the
configurable time budget.

## Application

The Streamlit application provides four main sections:

| Section | Description |
|---------|-------------|
| Protein Structure | Predicted structure and residue coordinates |
| Live Comparison | Interactive algorithm performance comparison |
| Benchmark Results | Experimental results and scalability analysis |
| Algorithm Architecture | Algorithm overview and complexity analysis |

### Input Parameters

- Amino acid or HP sequence.
- Literature benchmark presets.
- Algorithm selection.
- Execution time budget.
- Beam width.
- Interaction strength.
- Random seed.
- Optional Python memory profiling.

Protein length is automatically calculated from
the input sequence.

### Output Metrics

- Final protein structure.
- Energy and H-H contacts.
- Structural validity.
- Mathematical upper bound.
- Optimality certification.
- Execution time and memory consumption.
- Generated, valid and invalid candidates.
- Pruned and discarded configurations.
- Local optimization statistics.
- Replica exchange statistics.
- Convergence and scalability graphs.

## Experimental Evaluation

The algorithms are evaluated using both literature
benchmark sequences and synthetic protein sequences.

### Experimental Configuration

| Parameter | Value |
|-----------|-------|
| Literature sequences | 11 |
| Synthetic sequences | 18 |
| Total sequences | 29 |
| Algorithms | 3 |
| Seeds per sequence | 10 |
| Time budget | 2 seconds per algorithm |
| Beam width | 300 |
| REMC replicas | 16 |
| Total executions | 870 |

Synthetic sequences are generated using lengths of
10, 20, 40, 80, 100 and 200 residues, with different
hydrophobic residue proportions.

Each algorithm receives the same input sequences,
corresponding seeds and nominal execution budget.

### Evaluation Metrics

The experimental comparison considers:

- Solution quality.
- Structural validity.
- Execution time.
- Memory consumption.
- Search-space reduction.
- Number of explored configurations.
- Convergence speed.
- Scalability.

Solution quality is evaluated relative to mathematical
upper bounds and literature reference contact scores.

These ratios measure optimization quality within the
HP model, not biological prediction accuracy.

The observed search reduction measures eliminated
constructive candidates rather than the complete
theoretical search space.

Recorded benchmarks report peak process RAM.
Optional live profiling measures peak Python allocations
in a separate execution.

All recorded benchmarks use interaction strength 1.

### Benchmark Results

The complete experimental measurements are available
in the following CSV files:

| File | Description |
|------|-------------|
| [Detailed Results](results/final/2s_10seeds_w300/detailed.csv) | Individual executions |
| [Performance Summary](results/final/2s_10seeds_w300/summary.csv) | Aggregated algorithm comparison |
| [Scalability Analysis](results/final/2s_10seeds_w300/by_length.csv) | Results grouped by protein length |
| [Convergence History](results/final/2s_10seeds_w300/convergence.csv) | Solution improvements over time |

Reproduce the benchmark using:

```bash
python -m experiments.benchmark --seconds 2 --repeats 10 --width 300
```

### Experimental Observations

Branch and Bound provides exact search and optimality
certification, particularly for smaller sequences.

Beam Search provides fast constructive solutions and
better scalability for larger inputs.

The hybrid approach achieves stronger average solution
quality by combining diverse constructive searches
with probabilistic refinement.

The experimental results demonstrate the trade-off
between solution quality and computational efficiency.

## Testing

The project includes 33 automated tests covering:

- Protein representation and sequence conversion.
- Structural validity and collision detection.
- Energy evaluation.
- Mathematical upper bounds.
- Algorithm correctness.
- Anchored Beam Search.
- Pivot transformations and REMC.

Benchmark executions also validate returned structures
and independently verify their contact scores.

## Technologies

- Python
- Streamlit
- Pandas
- Matplotlib
- Graphviz
- psutil
- pytest

## Academic Documentation

The complete academic report includes mathematical
formulations, algorithm descriptions, pseudocode,
complexity analysis, experimental results and graphs.

[Academic Project Report (PDF)](docs/ProteinOptimization.pdf)

## References

- MINWALK-inspired mathematical contact bound:
  https://pubmed.ncbi.nlm.nih.gov/23899013/

- Thachuk, C., Shmygelska, A., and Hoos, H. H. (2007).
  A replica exchange Monte Carlo algorithm for protein
  folding in the HP model.
  https://doi.org/10.1186/1471-2105-8-342

## Conclusion

This project demonstrates how exact search, heuristic
construction and probabilistic optimization can be
combined to solve a computationally challenging
optimization problem.

The implementation emphasizes search-space reduction,
efficient data structures, mathematical analysis and
experimental comparison of algorithmic strategies.
