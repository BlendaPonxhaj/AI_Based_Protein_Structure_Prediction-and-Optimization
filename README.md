
# Protein Structure Optimization

Finding better protein conformations through efficient search,
mathematical bounds and local optimization.

**Developed by Blenda Ponxhaj**  
University of Prishtina · FIEK  
Design and Analysis of Algorithms

---

## The Challenge

How can we find a low-energy protein structure without exploring
every possible conformation?

Even in a simplified two-dimensional model, the number of possible
protein configurations grows exponentially with sequence length.

This project investigates three different ways of approaching
that problem:

- Searching systematically while eliminating unpromising branches.
- Restricting exploration to the most promising configurations.
- Improving an existing solution through structural transformations.

The objective is not simply to find a good structure, but to
understand the computational cost of finding it.

## Quick Start

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the interactive application:

```bash
python -m streamlit run app.py
```

Run the automated tests:

```bash
python -m pytest -q
```

Reproduce the experimental evaluation:

```bash
python -m experiments.benchmark --seconds 2 --repeats 3 --width 100
```

The optimization algorithms are implemented entirely in Python.
No external optimization engines or protein-folding libraries
are required.

## From Sequence to Structure

The protein is represented using the Hydrophobic-Polar (HP) model.

An amino acid sequence is converted into a binary sequence
of hydrophobic (H) and polar (P) residues.

The classification used in this implementation is:

| Type | Amino acids |
|---|---|
| Hydrophobic | A, C, F, I, L, M, V, W, Y |
| Polar | D, E, G, H, K, N, P, Q, R, S, T |

For example:

```text
ACDE → HHPP
```

Each residue is assigned an integer coordinate on a square lattice.

Consider the sequence HHHH:

```text
H1 ─── H2
:       │
H4 ─── H3
```

Solid lines represent consecutive residues.
The dotted connection represents a non-consecutive
hydrophobic contact.

This conformation has one H-H contact and an energy of -1
when the interaction strength is 1.

A structure is valid only when all residues occupy unique
positions and consecutive residues remain adjacent.

The energy function is:

$$
E(S)=-\varepsilon C_{HH}(S)
$$

where:

- S is a valid conformation.
- C_HH is the number of non-consecutive adjacent H-H pairs.
- ε is a positive interaction strength.

The solver maximizes the number of contacts, which is equivalent
to minimizing energy for any positive interaction strength.

## Search Engine

The three implemented strategies share the same protein
representation, energy function and global contact upper bound.

```mermaid
flowchart TD
    A[Input Sequence] --> B[HP Representation]
    B --> C[Contact Upper Bound]
    C --> D[Branch and Bound]
    C --> E[Beam Search]
    C --> F[Hybrid Search]
    F --> G[Constructive Search]
    G --> H[Pivot Optimization]
    D --> I[Best Valid Structure]
    E --> I
    H --> I
    I --> J[Experimental Metrics]
```

### Systematic Exploration — Branch and Bound

Branch and Bound constructs protein conformations using
depth-first search and backtracking.

Before expanding a partial structure, the algorithm evaluates
whether its remaining contact capacity could improve
the current best solution.

If improvement is impossible, the branch is eliminated.

Promising extensions are explored first to obtain stronger
solutions earlier and improve subsequent pruning opportunities.

The algorithm can prove optimality when the search is exhausted
or the global contact upper bound is reached.

If the time budget expires, the best valid structure found
so far is returned.

### Selective Exploration — Beam Search

Rather than retaining every possible partial structure,
Beam Search keeps only a limited collection of promising states.

At every construction level:

1. Generate valid extensions.
2. Calculate their accumulated H-H contacts.
3. Rank the candidates.
4. Retain at most B states.

The beam width B controls the balance between exploration
and computational cost.

Unlike Branch and Bound, Beam Search can discard a branch
that would eventually produce an optimal solution.

Its advantage is substantially lower computational cost
for longer sequences.

### Structural Refinement — Hybrid Search

The hybrid strategy begins with Beam Search and uses the
remaining execution budget to refine its best conformation.

Refinement is performed through pivot rotations.

A residue is selected as a pivot, and the remaining suffix
is rotated by 90, 180 or 270 degrees.

A proposed structure is accepted when it:

- Preserves chain connectivity.
- Contains no overlapping residues.
- Maintains or improves the current contact score.

Accepting equal-energy moves allows the algorithm to explore
different configurations on the same energy plateau.

The best solution is retained throughout the process.

## Avoiding Unnecessary Computation

The implementation reduces computational work at three levels.

### 1. Reducing the number of configurations

- Rotational symmetry is removed by fixing the first two residues.
- Reflection symmetry is reduced by restricting the first turn.
- Branches without sufficient remaining contact capacity are pruned.
- Trapped partial chains are rejected during Branch and Bound.
- Beam Search discards candidates outside the configured beam width.

### 2. Reducing the cost of evaluating configurations

Occupied coordinates and hydrophobic positions are maintained
using hash sets.

This provides expected constant-time membership checks.

During constructive search, the algorithm evaluates only
contacts introduced by the newly placed residue instead of
recalculating the energy of the complete partial structure.

Branch and Bound also reuses its current path through backtracking
rather than copying the entire structure at every recursive call.

### 3. Recognizing when further search is unnecessary

The solver calculates a global upper bound on the maximum
possible number of hydrophobic contacts.

Two mathematical bounds are combined:

- A parity-based contact capacity bound.
- A geometric bound inspired by MINWALK.

The geometric component is defined as:

$$
U_g=\max(0,2m-b-\lceil 2\sqrt{m+s}\rceil)
$$

where m is the number of hydrophobic residues, b is the number
of consecutive H-H bonds and s is the number of H-P-H patterns.

The combined upper bound is:

$$
U=\min(U_p,U_g)
$$

Reaching this bound certifies optimality and removes the need
for additional exploration.

The project implements the upper-bound technique proposed
in the MINWALK research, not the complete MINWALK algorithm.

## Computational Cost

Let n denote protein length, B denote beam width and
T denote the number of local optimization attempts.

| Search strategy | Worst-case time | Auxiliary space |
|---|---|---|
| Branch and Bound | O(3^n) | O(n) |
| Beam Search | O(Bn² + nB log B) | O(Bn) |
| Hybrid Search | O(Bn² + nB log B + Tn) | O(Bn) |

Branch and Bound remains exponential because each residue
can have up to three non-backtracking extensions.

Beam Search processes at most O(B) states per level,
with additional costs for copying and sorting candidates.

The hybrid algorithm adds O(n) work per local search attempt
for coordinate transformations, validation and energy evaluation.

### Supporting operations

| Operation | Time | Auxiliary space |
|---|---|---|
| Sequence conversion | O(n) | O(n) |
| Structure validation | O(n) | O(n) |
| Energy evaluation | O(n) | O(n) |
| Global upper bound | O(n) | O(1) |
| Neighbor generation | O(1) | O(1) |
| Incremental contact evaluation | O(1) | O(1) |

These bounds assume average constant-time hash operations
and exclude visualization and benchmark infrastructure.

## Experimental Investigation

The experiments were designed to answer three questions:

1. How does each search strategy scale with protein length?
2. How much solution quality is sacrificed by limiting exploration?
3. Does local refinement justify its additional computational cost?

### Experimental setup

| Parameter | Configuration |
|---|---|
| Literature benchmark sequences | 11 |
| Generated sequences | 18 |
| Synthetic sequence lengths | 10, 20, 40, 80, 100, 200 |
| Hydrophobic densities | 30%, 50%, 70% |
| Random seeds | 1, 2, 3 |
| Time budget | 2 seconds |
| Beam width | 100 |
| Total executions | 261 |

Each execution runs in a separate process for memory
measurement isolation.

The experimental framework records energy, validity,
contact scores, execution time, peak RAM, candidate statistics,
search reduction and convergence history.

## What the Experiments Reveal

### Finding 1 — Exhaustive exploration does not scale well

Branch and Bound performs strongly for short sequences,
but its exponential search cost becomes increasingly
restrictive under a fixed execution budget.

Average contact score relative to the mathematical upper bound:

| Length | Branch and Bound | Beam | Hybrid |
|---:|---:|---:|---:|
| 10 | 100.00% | 94.44% | 94.44% |
| 20 | 93.33% | 88.89% | 88.89% |
| 40 | 53.36% | 85.42% | 85.42% |
| 80 | 23.65% | 80.39% | 81.40% |
| 100 | 18.21% | 80.36% | 80.36% |
| 200 | 8.05% | 84.21% | 84.34% |

Beam Search maintains considerably stronger solution
quality as the problem size increases.

### Finding 2 — Restricted search offers an effective trade-off

Results for the literature benchmark:

| Algorithm | Avg. contacts | Reference ratio | Runtime (s) | RAM (MiB) |
|---|---:|---:|---:|---:|
| Branch and Bound | 9.03 | 45.32% | 1.9149 | 20.81 |
| Beam Search | 25.85 | 90.46% | 0.0511 | 21.80 |
| Hybrid Search | 26.00 | 91.10% | 2.0000 | 21.86 |

Results for the synthetic benchmark:

| Algorithm | Avg. contacts | Bound ratio | Runtime (s) | RAM (MiB) |
|---|---:|---:|---:|---:|
| Branch and Bound | 7.22 | 49.43% | 1.5050 | 20.77 |
| Beam Search | 28.30 | 85.62% | 0.0806 | 22.04 |
| Hybrid Search | 28.35 | 85.81% | 1.5569 | 21.95 |

Beam Search provides the strongest overall quality-runtime
trade-off in the recorded experiments.

### Finding 3 — Additional computation does not always produce
a better solution

The hybrid strategy was compared against Beam Search
across 87 paired executions.

| Comparison | Executions |
|---|---:|
| Improved solution | 6 |
| Equal solution | 81 |
| Worse solution | 0 |

Although local refinement improves some conformations,
its average runtime is approximately 24.9 times
that of standalone Beam Search.

This indicates that the current pivot-based neighborhood
provides limited improvements after constructive optimization.

The result demonstrates why adding another optimization
technique must be justified experimentally rather than
assumed to improve overall efficiency.

### Finding 4 — Search reduction is measurable

The observed constructive search reduction is calculated as:

$$
R=\frac{P+S+D}{V_s}\times100
$$

where:

- P represents pruned states.
- S represents symmetry eliminations.
- D represents discarded beam candidates.
- V_s represents valid constructive candidates, including the root.

| Algorithm | Literature | Synthetic |
|---|---:|---:|
| Branch and Bound | 60.03% | 55.43% |
| Beam Search | 57.46% | 56.30% |
| Hybrid Search | 57.46% | 56.30% |

This metric describes the reduction among considered
constructive states.

It does not estimate the exact percentage of the entire
theoretical search space eliminated.

Local search attempts are excluded from the denominator.

## Correctness and Reliability

Every benchmark execution validates its final structure
and independently recalculates its energy.

The recorded experimental results contain:

- 261 valid final structures.
- 0 invalid final structures.
- 42 certified optimal solutions.

Optimality certification is treated separately from
matching a literature reference score.

The automated test suite covers representation,
validation, energy calculation, mathematical bounds,
algorithm behavior, convergence and comparison against
exhaustive enumeration for small instances.

```bash
python -m pytest -q
```

## Interactive Application

The Streamlit interface connects the optimization engine
with an interactive experimental environment.

Users can provide an amino acid or HP sequence,
select algorithms and configure the execution budget,
beam width and interaction strength.

The application contains three sections:

| Section | Purpose |
|---|---|
| Protein Structure | Visualize conformations, contacts and coordinates |
| Experimental Results | Compare quality, runtime, memory, convergence and scalability |
| Algorithm Architecture | Explain workflows, optimization techniques and complexity |

Live memory measurements represent peak traced Python allocations.
Recorded benchmark measurements represent peak process RAM.

These measurements use different methods and should not
be compared directly.

## Using the Solver Directly

The optimization engine can also be used independently
of the graphical interface.

```python
from src.algorithms.solver import solve

result = solve(
    sequence="HPHPPHHPHPPHPHHPPHPH",
    algorithm="HYBRID",
    seconds=2.0,
    beam_width=100,
    seed=42
)

print(result.contacts)
print(result.energy)
print(result.optimal)
print(result.protein.coords)
```

Supported algorithm identifiers:

| Identifier | Strategy |
|---|---|
| EXACT | Branch and Bound |
| BEAM | Beam Search |
| HYBRID | Beam Search with local refinement |

## Repository Guide

The implementation is intentionally organized around
a small number of components.

```text
src/
    protein.py               Representation and validity
    energy.py                Contact evaluation
    minwalk_bound.py         Mathematical upper bounds
    algorithms/
        solver.py            Optimization engine

experiments/
    benchmark.py             Experimental framework
    benchmark_literature.py  Reference sequences

tests/                       Automated correctness tests
results/                     Experimental data
app.py                       Streamlit interface
requirements.txt             Python dependencies
```

The recorded results for the current implementation are
available in:

```text
results/python_simplified/2s_3seeds_w100/
```

| File | Contents |
|---|---|
| detailed.csv | Individual benchmark executions |
| summary.csv | Aggregated algorithm performance |
| by_length.csv | Scalability measurements |
| convergence.csv | Best-solution improvement history |

## Scope and Limitations

This project is an investigation of combinatorial optimization
using a simplified protein representation.

It does not attempt to reproduce complete biochemical
interactions or predict biologically accurate 3D structures.

The mathematical upper bound may be higher than the actual
optimal contact score.

Beam Search is not guaranteed to find the global optimum,
and pivot-based refinement can become trapped in local optima.

Local Search is evaluated as part of the hybrid strategy
rather than independently.

Finally, time-limited results depend on hardware performance,
and the three-seed experimental configuration provides
limited statistical coverage.

## Final Perspective

The experiments demonstrate that the most exhaustive algorithm
is not necessarily the most effective under practical
computational constraints.

Branch and Bound offers exactness and optimality certification.

Beam Search provides scalability through selective exploration.

Hybrid Search introduces structural refinement, but its
additional computational cost must be balanced against
the improvement it achieves.

The central contribution of this project is the implementation
and experimental investigation of these trade-offs within
a shared, transparent optimization framework.

## Research Foundations

- Giaquinta, E., and Pozzi, L. (2013).
  *An effective exact algorithm and a new upper bound for
  the number of contacts in the hydrophobic-polar
  two-dimensional lattice model.*
  https://pubmed.ncbi.nlm.nih.gov/23899013/

- Thachuk, C., Shmygelska, A., and Hoos, H. H. (2007).
  *A replica exchange Monte Carlo algorithm for protein
  folding in the HP model.*
  https://doi.org/10.1186/1471-2105-8-342


## Documentation

[Academic Project Report (PDF)](docs/Protein2D.pdf)