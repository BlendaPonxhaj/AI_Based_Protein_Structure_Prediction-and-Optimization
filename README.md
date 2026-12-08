
# AI-Based Protein Structure Prediction and Optimization

**Developed by Blenda Ponxhaj**  
University of Prishtina – FIEK  
Design and Analysis of Algorithms

---

## 1. Project Overview

Protein structure prediction represents a challenging
computational optimization problem because the number of
possible protein conformations grows exponentially with
the length of the amino acid sequence.

This project investigates how different algorithmic
strategies can efficiently explore this large solution
space and identify high-quality protein structures
according to a predefined energy function.

The problem is formulated using the two-dimensional
Hydrophobic-Polar (HP) lattice model.

Three optimization approaches are implemented:

- Branch and Bound
- Beam Search
- Hybrid Optimization combining Beam Search and
  Pivot Local Search

The project focuses on algorithm design, mathematical
bounds, search-space reduction, computational complexity
and experimental performance.

All optimization algorithms are implemented entirely in
pure Python, without external protein-folding libraries,
optimization engines, C++ or Numba acceleration.

---

## 2. Project Objectives

The main objectives of this project are to:

- Represent amino acid sequences computationally.
- Generate valid protein conformations.
- Define and implement an energy function.
- Explore an exponentially growing search space.
- Implement exact and heuristic search algorithms.
- Reduce unnecessary computational exploration.
- Improve candidate structures through local transformations.
- Analyze time and space complexity.
- Compare solution quality and computational efficiency.
- Evaluate scalability across different protein lengths
  and hydrophobic compositions.

---

## 3. Installation and Execution

### Requirements

- Python 3.10 or newer
- pip

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Launch the application

```bash
python -m streamlit run app.py
```

The application provides interactive protein visualization,
algorithm execution, performance comparison and
scalability analysis.

### Run automated tests

```bash
python -m pytest -q
```

### Reproduce the benchmark

```bash
python -m experiments.benchmark --seconds 2 --repeats 3 --width 100
```

---

## 4. Protein Representation

### 4.1. Hydrophobic-Polar Model

The Hydrophobic-Polar model simplifies the standard amino
acid alphabet into two groups.

| Symbol | Meaning |
|--------|---------|
| H | Hydrophobic amino acid |
| P | Polar amino acid |

The classification used in this implementation is:

| Type | Amino acids |
|------|-------------|
| Hydrophobic | A, C, F, I, L, M, V, W, Y |
| Polar | D, E, G, H, K, N, P, Q, R, S, T |

For example:

```text
Amino acid sequence: ACDE
HP representation:   HHPP
```

The application accepts both standard amino acid
sequences and directly specified HP sequences.

### 4.2. Two-Dimensional Lattice

Each residue is represented by an integer coordinate
on a square lattice.

A protein conformation is defined as:

```math
S=(p_1,p_2,\ldots,p_n)
```

where:

```math
p_i=(x_i,y_i)
```

Each residue can be placed in one of four neighboring
directions:

```text
          (x, y+1)
              |
(x-1, y) -- (x,y) -- (x+1, y)
              |
          (x, y-1)
```

The protein is therefore represented as a self-avoiding
walk on a two-dimensional square lattice.

### 4.3. Structural Validity

Every protein conformation must satisfy two conditions.

**Unique coordinates**

Two residues cannot occupy the same lattice position.

```math
p_i\neq p_j,\quad i\neq j
```

**Chain connectivity**

Consecutive residues must remain adjacent.

```math
|x_i-x_{i+1}|+|y_i-y_{i+1}|=1
```

Configurations that violate either condition are rejected.

Hash-based position lookup is used to efficiently detect
overlapping residues.

The implementation supports sequences containing between
3 and 200 residues.

---

## 5. Energy Function

The optimization objective is to minimize the energy
of a protein conformation.

The implemented energy function rewards favorable
non-consecutive hydrophobic interactions.

A favorable H-H contact occurs when two hydrophobic
residues:

- Occupy adjacent lattice positions.
- Are not consecutive in the original protein sequence.

The energy function is defined as:

```math
E(S)=-\varepsilon C_{HH}(S)
```

where:

- S represents a valid protein conformation.
- C_HH(S) represents the number of favorable H-H contacts.
- ε represents the positive interaction strength.

The default interaction strength is 1.

### Example

Consider the sequence HHHH arranged as follows:

```text
H1 ─── H2
:       │
H4 ─── H3
```

The consecutive chain connections are:

```text
H1-H2
H2-H3
H3-H4
```

The dotted connection between H1 and H4 represents
a favorable non-consecutive hydrophobic contact.

Therefore:

```text
H-H contacts = 1
Energy = -1
```

A higher number of favorable contacts produces a
lower energy value.

### Interaction Strength

The interaction strength is configurable through the
application interface.

| H-H contacts | Interaction strength | Energy |
|--------------|----------------------|--------|
| 10 | 0.5 | -5 |
| 10 | 1.0 | -10 |
| 10 | 2.0 | -20 |

Positive interaction strength scales the reported
energy without changing the ordering of solutions.

Internally, the optimization algorithms maximize the
number of H-H contacts.

Invalid configurations are rejected rather than assigned
a collision penalty.

---

## 6. Search Space

Each residue can theoretically occupy one of four
neighboring lattice positions.

After fixing the initial direction, the previous
residue occupies one of these positions.

Consequently, each construction step has at most
three possible non-backtracking continuations.

For a protein containing n residues, the number of
possible conformations is bounded by:

```math
O(3^n)
```

This exponential growth makes exhaustive enumeration
computationally expensive.

The implemented algorithms address this challenge
through:

- Mathematical upper bounds.
- Branch pruning.
- Symmetry reduction.
- Heuristic candidate selection.
- Beam width limitation.
- Local structural optimization.

---

## 7. Mathematical Upper Bound

The implementation uses a MINWALK-inspired mathematical
bound to estimate the maximum possible number of
favorable H-H contacts.

This bound provides a theoretical limit against which
the discovered solutions can be evaluated.

### 7.1. Parity-Based Contact Bound

A square lattice has a checkerboard structure.

Moving between neighboring positions changes the
parity of the lattice coordinate.

As a result, residues can form neighboring contacts
only when their sequence indices have opposite parity.

An internal hydrophobic residue has at most two
available non-bonded neighboring positions.

A terminal hydrophobic residue has at most three.

The contact capacities are calculated separately
for even and odd sequence indices.

```math
U_{\text{parity}}
=
\min(C_{\text{even}},C_{\text{odd}})
```

Each favorable H-H contact consumes one contact
capacity from each parity group.

Therefore, the smaller capacity determines the
maximum number of possible contacts under this bound.

### 7.2. Geometric Bound

The geometric bound considers the contact capacity
and boundary requirements of a compact lattice
configuration.

```math
U_{\text{geometry}}
=
\max\left(
0,\,
2m-b-\left\lceil\sqrt{4(m+s)}\right\rceil
\right)
```

where:

- m is the number of hydrophobic residues.
- b is the number of consecutive H-H chain bonds.
- s is the number of H-P-H patterns.

### 7.3. Combined Bound

The final upper bound is obtained by combining
the two mathematical bounds.

```math
U=
\min(U_{\text{parity}},U_{\text{geometry}})
```

The combined bound is used for:

- Evaluating solution quality.
- Identifying the maximum possible contact score.
- Certifying optimal solutions.
- Supporting early search termination.

If a valid structure reaches the mathematical upper
bound, no better structure can exist under the
implemented model.

The upper bound calculation requires O(n) time
and O(1) auxiliary space.

The project implements the mathematical bound inspired
by MINWALK rather than the complete MINWALK algorithm.

---

## 8. Algorithm Architecture

```mermaid
flowchart TD
    A[Protein Sequence] --> B[HP Representation]
    B --> C[Calculate Contact Upper Bound]

    C --> D[Branch and Bound]
    C --> E[Beam Search]
    C --> F[Hybrid Optimization]

    F --> G[Beam Search Construction]
    G --> H[Pivot Local Search]

    D --> I[Best Valid Structure]
    E --> I
    H --> I

    I --> J[Energy and Validity Evaluation]
    J --> K[Performance Comparison]
    K --> L[Visualization and Experimental Analysis]
```

Each algorithm operates within the same computational
representation, energy model and configurable
execution budget.

This provides a common framework for comparing
different optimization strategies.

---

## 9. Branch and Bound

### 9.1. Overview

Branch and Bound is the exact search approach
implemented in this project.

The algorithm explores protein conformations using
Depth-First Search and backtracking.

Instead of evaluating every possible conformation,
it eliminates branches that cannot produce a better
solution than the best currently known structure.

### 9.2. Search Process

The first two residues are placed at fixed coordinates:

```text
p1 = (0, 0)
p2 = (1, 0)
```

The remaining residues are added incrementally.

For every partial configuration, the algorithm:

1. Generates neighboring positions.
2. Rejects overlapping positions.
3. Eliminates symmetric configurations.
4. Calculates the additional H-H contacts.
5. Estimates the maximum possible contact score.
6. Prunes branches that cannot improve the best solution.
7. Explores promising moves first.
8. Updates the best complete conformation.
9. Backtracks to explore alternative branches.

### 9.3. Branch Bound

The algorithm maintains:

- The contact score of the current partial structure.
- Available contact capacities of placed residues.
- Remaining hydrophobic capacities by index parity.

The branch-specific bound is calculated as:

```math
U_{\text{branch}}
=
C_{\text{current}}
+
\min(a+b,e+a,o+b)
```

where:

- C_current is the current contact score.
- a and b are the remaining even and odd
  hydrophobic contact capacities.
- e and o are the available even and odd
  contact capacities of placed residues.

If:

```math
U_{\text{branch}}\leq C_{\text{best}}
```

the branch cannot improve the current best solution
and is eliminated.

### 9.4. Simplified Pseudocode

```text
BranchAndBound(state):

    if time budget is exhausted:
        return

    if best score reaches global upper bound:
        return

    if state is complete:
        update best solution
        return

    calculate branch upper bound

    if branch upper bound <= best score:
        prune branch
        return

    generate valid neighboring positions

    order positions by additional contacts

    for each position:
        extend current structure
        BranchAndBound(updated state)
        undo the last placement
```

### 9.5. Optimizations

The implemented Branch and Bound algorithm uses:

- Depth-first exploration.
- Incremental contact evaluation.
- Mathematical branch pruning.
- Fixed initial direction.
- Reflection symmetry reduction.
- Branch ordering.
- Trapped-chain detection.
- In-place backtracking.

### 9.6. Optimality Certification

Branch and Bound can certify an optimal solution when:

- The best solution reaches the global upper bound.
- The complete pruned search finishes without
  exhausting the time budget.

If the time budget is reached first, the algorithm
returns its best valid solution found so far.

---

## 10. Beam Search

### 10.1. Overview

Beam Search is a heuristic constructive search
algorithm designed to explore promising configurations
without retaining the complete search tree.

Instead of storing every generated candidate, Beam
Search keeps only a limited number of promising
partial structures at each construction level.

This number is called the beam width.

```text
B = maximum number of retained partial structures
```

### 10.2. Search Process

At every construction level:

1. Expand the currently retained configurations.
2. Reject overlapping positions.
3. Eliminate symmetric configurations.
4. Calculate the contact score of each candidate.
5. Randomize the ordering of equally scored candidates.
6. Rank the candidates by contact score.
7. Retain at most B candidates.
8. Continue with the next residue.

For example, with beam width B = 3:

```text
Current beam:

    S1       S2       S3
     |        |        |
   Expand   Expand   Expand

Generated candidates:

    C1 C2 C3 C4 C5 C6 C7

Rank by contact score:

    C4 C1 C6 C2 C7 C3 C5

Retain:

    C4 C1 C6

Discard the remaining candidates.
```

This process limits the number of partial
configurations retained at every depth.

### 10.3. Heuristic Evaluation

Candidates are ranked according to the number of
favorable H-H contacts already formed.

```math
f(S)=C_{HH}(S)
```

Higher contact scores receive higher priority.

Randomized tie-breaking provides diversity among
partial configurations with identical scores.

### 10.4. Beam Width

| Beam width | Computational behavior |
|------------|------------------------|
| Small | Lower computational cost |
| Medium | Balance between exploration and cost |
| Large | Greater exploration and memory requirements |

Increasing the beam width allows more alternative
configurations to be retained.

The default beam width used in this implementation
is 100.

### 10.5. Simplified Pseudocode

```text
BeamSearch(sequence, B):

    beam = initial configuration

    for each remaining residue:

        candidates = empty collection

        for each state in beam:

            generate neighboring positions

            reject invalid positions

            calculate additional contacts

            add valid candidates

        if complete structures are generated:
            update best solution

        rank candidates by contact score

        beam = best B candidates

        if time budget is exhausted:
            stop

    return best complete structure
```

Beam Search provides a computationally efficient
alternative to exhaustive exploration.

It returns the best complete conformation found,
without generally requiring exploration of the
entire search space.

---

## 11. Hybrid Optimization

### 11.1. Overview

The hybrid algorithm combines Beam Search with
Pivot Local Search.

The constructive phase generates a promising
complete protein conformation.

The refinement phase attempts to improve that
conformation through valid structural transformations.

```mermaid
flowchart TD
    A[Protein Sequence] --> B[Beam Search]
    B --> C[Best Complete Conformation]
    C --> D[Select Random Pivot]
    D --> E[Rotate Protein Segment]
    E --> F{Valid Structure?}
    F -->|No| D
    F -->|Yes| G[Evaluate Contact Score]
    G --> H{Equal or Better Score?}
    H -->|Yes| I[Accept Candidate]
    H -->|No| J[Retain Current Structure]
    I --> K[Update Global Best]
    J --> L{Stopping Condition?}
    K --> L
    L -->|No| D
    L -->|Yes| M[Return Best Structure]
```

### 11.2. Constructive Phase

Beam Search is first applied to construct a valid
protein structure.

This provides an initial candidate that already
contains favorable hydrophobic interactions.

Starting from a promising conformation allows local
optimization to focus on structural improvement
rather than beginning from an arbitrary configuration.

### 11.3. Refinement Phase

After Beam Search finishes, the remaining execution
budget is used for Pivot Local Search.

The algorithm repeatedly:

- Selects a random pivot residue.
- Rotates the remaining protein segment.
- Checks structural validity.
- Evaluates the candidate contact score.
- Accepts configurations with equal or improved scores.
- Stores improvements to the global best solution.

The hybrid algorithm terminates when:

- The mathematical upper bound is reached.
- The execution budget is exhausted.

A valid straight-chain structure is maintained as
an initial fallback, ensuring that a valid result
is available even when constructive search cannot
finish within the given budget.

---

## 12. Pivot Local Search

### 12.1. Motivation

A complete protein conformation can often be
improved by modifying its geometry.

Instead of reconstructing the entire protein,
Pivot Local Search modifies an existing structure
through rotations around a selected residue.

This enables additional exploration after the
constructive search phase.

### 12.2. Pivot Transformation

A random residue is selected as the pivot point.

The prefix of the protein remains unchanged.

The suffix following the pivot is rotated by one
of the following angles:

- 90 degrees.
- 180 degrees.
- 270 degrees.

For example:

```text
Before rotation:

H1 ─ H2 ─ H3 ─ P4 ─ H5
          ^
        Pivot


After a 90-degree rotation:

                  H5
                   |
                  P4
                   |
H1 ─ H2 ───────── H3
                   ^
                 Pivot
```

The sequence order remains unchanged, while the
spatial arrangement of the residues is modified.

### 12.3. Mathematical Transformation

Let the pivot coordinate be:

```math
p=(x_p,y_p)
```

For a residue located at:

```math
q=(x,y)
```

its relative coordinates are:

```math
d_x=x-x_p,\qquad d_y=y-y_p
```

A 90-degree counterclockwise rotation transforms
these coordinates into:

```math
(d_x',d_y')=(-d_y,d_x)
```

The new absolute position is:

```math
q'=(x_p+d_x',y_p+d_y')
```

Repeating the transformation produces rotations
of 180 and 270 degrees.

### 12.4. Structural Validation

After rotation, the candidate structure is
validated.

The transformation is rejected if:

- Two residues occupy the same position.
- Consecutive residues are no longer connected.

Only valid protein conformations are evaluated
for acceptance.

### 12.5. Acceptance Rule

Let:

- C_current represent the current contact score.
- C_candidate represent the new contact score.

The candidate is accepted when:

```math
C_{\text{candidate}}\geq C_{\text{current}}
```

Equivalently, in terms of energy:

```math
E_{\text{candidate}}\leq E_{\text{current}}
```

There are three possible outcomes:

| Candidate score | Decision |
|-----------------|----------|
| Better | Accept and record improvement |
| Equal | Accept for additional exploration |
| Worse | Reject |

Accepting equal-energy configurations allows
the algorithm to explore different structures
within the same energy level.

These regions are known as fitness plateaus.

Strict improvements update the global best
structure and convergence history.

### 12.6. Simplified Pseudocode

```text
PivotLocalSearch(initial structure):

    current = initial structure
    best = initial structure

    while time remains:

        select random pivot

        select rotation angle

        candidate = rotate suffix

        if candidate is invalid:
            reject candidate
            continue

        evaluate candidate contact score

        if candidate score >= current score:

            current = candidate

            if candidate score > best score:
                best = candidate

        if best score reaches upper bound:
            return best

    return best
```

### 12.7. Role in Hybrid Optimization

Beam Search provides efficient constructive
exploration.

Pivot Local Search adds the ability to modify
complete protein structures.

The combination provides a hybrid optimization
strategy that balances initial solution generation
with subsequent structural refinement.

---

## 13. Search-Space Reduction Techniques

Several complementary techniques are implemented
to improve computational efficiency.

### Fixed Initial Direction

The first two residues are placed at:

```text
(0, 0)
(1, 0)
```

This avoids repeatedly exploring equivalent
rotations and translations of the same structure.

### Reflection Symmetry

Mirror-image configurations can produce identical
contact scores.

The first non-horizontal movement is restricted
to one side of the horizontal axis.

This eliminates equivalent reflected configurations
during constructive search.

### Collision Detection

Occupied lattice positions are stored in hash-based
collections.

A candidate position can therefore be checked
in average constant time.

### Mathematical Pruning

Branch and Bound estimates the maximum achievable
score of partial configurations.

Branches that cannot improve the current best
solution are discarded.

### Branch Ordering

Neighboring positions are ordered by their
additional contact gain.

This allows promising branches to be explored
earlier.

Discovering stronger solutions earlier can increase
the effectiveness of subsequent pruning.

### Trapped-Chain Detection

A partial structure is rejected when its final
residue has no available neighboring position
and additional residues still need to be placed.

### Beam Width Limitation

Beam Search retains only the most promising
partial structures.

This prevents the retained search frontier from
growing exponentially.

### Incremental Contact Evaluation

During constructive search, only the contacts
introduced by the newly placed residue are
evaluated.

This avoids recalculating the complete energy
function after every placement.

### Global Upper Bound

All algorithms can terminate early when their
best valid solution reaches the mathematical
contact upper bound.

### Optimization Summary

| Technique | Branch and Bound | Beam Search | Hybrid |
|-----------|------------------|-------------|--------|
| Collision detection | Yes | Yes | Yes |
| Fixed initial direction | Yes | Yes | Yes |
| Reflection symmetry | Yes | Yes | Yes |
| Branch pruning | Yes | No | No |
| Branch ordering | Yes | No | No |
| Trapped-chain detection | Yes | No | No |
| Beam width limitation | No | Yes | Yes |
| Incremental contact evaluation | Yes | Yes | Yes |
| Global upper bound | Yes | Yes | Yes |
| Pivot transformations | No | No | Yes |

Mathematical pruning eliminates branches that
cannot improve the current solution.

Beam truncation performs heuristic elimination
by retaining only selected candidates.

---

## 14. Data Structures

The implementation uses lightweight Python
data structures.

| Data structure | Purpose |
|----------------|---------|
| Tuple | Immutable coordinate sequences |
| List | Current paths and candidate collections |
| Set | Occupied positions and hydrophobic positions |
| Frozenset | Immutable position collections in beam states |
| Dictionary | Coordinate lookup and search statistics |
| Dataclass | Protein and result representation |

### Protein Representation

The Protein dataclass stores:

- The HP sequence.
- The corresponding lattice coordinates.

### Optimization Result

The Result dataclass stores:

- The best valid protein structure.
- The final number of contacts.
- The certified upper bound.
- The optimality status.
- The execution time.
- Search statistics.
- Convergence history.

The energy score is calculated directly from
the contact score.

Using immutable coordinates helps preserve
stored candidate structures, while hash-based
collections support efficient position lookup.

---

## 15. Computational Complexity

Let:

- n be the protein length.
- B be the maximum beam width.
- T be the number of local transformation attempts.

### Complexity Summary

| Algorithm | Time Complexity | Auxiliary Space |
|-----------|-----------------|-----------------|
| Branch and Bound | O(3^n) | O(n) |
| Beam Search | O(Bn² + nB log B) | O(Bn) |
| Hybrid | O(Bn² + nB log B + Tn) | O(Bn) |

The analysis assumes average constant-time
hash operations.

### 15.1. Branch and Bound

Each construction level has at most three
non-backtracking continuations.

The worst-case number of explored states is
therefore exponential:

```math
O(3^n)
```

The algorithm uses depth-first traversal and
in-place backtracking.

It stores the current path, occupied positions,
remaining capacities and recursion information.

The auxiliary space complexity is:

```math
O(n)
```

Mathematical pruning reduces the number of
states explored in practice.

### 15.2. Beam Search

Beam Search retains at most B partial structures
at every construction level.

Each retained state generates a constant number
of neighboring candidates.

Sorting the candidates requires:

```math
O(B\log B)
```

work per construction level.

Copying coordinate sequences and occupied-position
collections may require O(n) work per candidate.

Across n construction levels:

```math
O(Bn^2+nB\log B)
```

The retained beam contains at most B structures,
each containing at most n residues.

Therefore:

```math
O(Bn)
```

is the auxiliary space complexity.

### 15.3. Pivot Local Search

Each pivot transformation may rotate up to n
residues.

Structural validation and full contact evaluation
also require linear work.

The cost of one local transformation attempt is:

```math
O(n)
```

For T attempts:

```math
O(Tn)
```

The current and candidate conformations require:

```math
O(n)
```

auxiliary space.

### 15.4. Hybrid Algorithm

The hybrid algorithm combines one constructive
Beam Search phase with Pivot Local Search.

Its total computational complexity is:

```math
O(Bn^2+nB\log B+Tn)
```

The constructive and refinement phases execute
sequentially.

The auxiliary space complexity is dominated
by the retained beam:

```math
O(Bn)
```

These expressions describe the computational
work performed by the algorithms.

Actual execution is additionally restricted by
the configurable time budget.

---

## 16. Application Inputs

The Streamlit application supports the following
input parameters:

| Parameter | Description |
|-----------|-------------|
| Protein sequence | Amino acid or HP sequence |
| Sequence preset | Custom or literature sequence |
| Protein length | Automatically calculated |
| Algorithm selection | Exact, heuristic or hybrid |
| Time budget | Execution budget per algorithm |
| Beam width | Number of retained beam candidates |
| Interaction strength | Positive energy scaling factor |

The solver also supports a configurable random
seed when used directly from Python.

The graphical application uses the solver's
default random seed.

The protein length is derived from the input
sequence to avoid inconsistent input values.

---

## 17. Application Outputs

The application produces:

- The predicted protein conformation.
- Two-dimensional residue coordinates.
- Final energy.
- Number of favorable H-H contacts.
- Certified contact upper bound.
- Structural validity.
- Optimality status.
- Execution time.
- Time required to discover the best solution.
- Number of explored states.
- Generated candidates.
- Valid and invalid candidates.
- Pruned and discarded candidates.
- Local transformation attempts.
- Local improvements.
- Memory consumption.
- Convergence graphs.
- Algorithm comparison.
- Scalability analysis.

### Application Sections

| Section | Purpose |
|---------|---------|
| Protein Structure | Visualize protein conformations and coordinates |
| Experimental Results | Compare algorithms and analyze scalability |
| Algorithm Architecture | Explain algorithms, mathematical bounds and complexity |

### Structure Visualization

The visualization distinguishes:

- Hydrophobic residues.
- Polar residues.
- Consecutive chain connections.
- Favorable non-consecutive H-H contacts.

The coordinate representation is also available
in textual table format.

---

## 18. Experimental Methodology

The experimental evaluation investigates both
solution quality and computational efficiency.

The experiments use two categories of protein
sequences.

### 18.1. Literature Dataset

The literature dataset contains 11 benchmark
sequences with reference contact scores.

These reference scores provide an additional
basis for evaluating solution quality.

The sequences cover protein lengths ranging
from 20 to 100 residues.

### 18.2. Synthetic Dataset

The synthetic dataset contains 18 generated
protein sequences.

The evaluated lengths are:

```text
10, 20, 40, 80, 100, 200
```

Each length is evaluated using three
hydrophobic residue proportions:

```text
30%, 50%, 70%
```

This evaluates both:

- The effect of increasing sequence length.
- The effect of changing hydrophobic composition.

One sequence is generated for each combination
of length and hydrophobic proportion.

Synthetic sequence generation uses a fixed
random seed of 2026 for reproducibility.

### 18.3. Benchmark Configuration

| Parameter | Value |
|-----------|-------|
| Literature sequences | 11 |
| Synthetic sequences | 18 |
| Total sequences | 29 |
| Algorithms | 3 |
| Random seeds | 1, 2, 3 |
| Time budget | 2 seconds per algorithm |
| Beam width | 100 |
| Interaction strength | 1 |

The total number of recorded executions is:

```text
29 sequences × 3 algorithms × 3 seeds
= 261 executions
```

Each algorithm receives the same sequences,
corresponding random seeds and nominal
execution budget.

Every benchmark execution runs in a separate
process.

Actual execution times may differ because
algorithms can complete their search or
certify optimality before the budget expires.

---

## 19. Evaluation Metrics

### 19.1. Solution Quality

Solution quality is measured through:

- The final number of H-H contacts.
- The final energy score.

A larger contact score corresponds to a
lower energy value.

### 19.2. Upper Bound Ratio

The upper bound ratio compares the discovered
contact score with the mathematical upper bound.

```math
Q_{\text{bound}}
=
\frac{C_{\text{found}}}{U}
```

A ratio of one indicates that the mathematical
upper bound has been reached.

When the upper bound is zero, the ratio is
defined as one.

### 19.3. Reference Ratio

For literature sequences, solution quality
can also be compared with reference values.

```math
Q_{\text{reference}}
=
\frac{C_{\text{found}}}{C_{\text{reference}}}
```

This measures the quality of the discovered
solution relative to the recorded reference.

The upper bound ratio and reference ratio
measure optimization quality within the HP
model, not biological prediction accuracy.

### 19.4. Execution Time

Execution time measures the actual duration
of the optimization algorithm.

The execution budget acts as a stopping
condition rather than a required duration.

### 19.5. Memory Consumption

Two different memory measurements are provided.

**Live execution**

Peak traced Python allocations are measured
using tracemalloc.

**Recorded benchmark**

Peak process RAM is measured for each
independent benchmark process.

These measurements represent different
memory quantities.

Live memory tracing also introduces runtime
overhead, so the recorded benchmark provides
the primary performance measurements.

### 19.6. Search Statistics

The implementation records:

| Statistic | Description |
|-----------|-------------|
| nodes | Explored constructive states |
| generated | Generated candidate proposals |
| valid | Structurally valid candidate proposals |
| invalid | Rejected invalid proposals |
| symmetry | Symmetric configurations eliminated |
| pruned | Mathematical or trapped-chain pruning events |
| discarded | Candidates removed by beam truncation |
| complete | Complete constructive configurations |
| local_attempts | Attempted pivot transformations |
| local_improvements | Strict improvements during local search |
| search_candidates | Considered valid constructive states |

Generated candidates may include both partial
conformations and complete local transformation
proposals.

### 19.7. Observed Search Reduction

The observed constructive search reduction
is calculated as:

```math
R_{\text{search}}
=
\frac{P+S+D}{V_s}\times100
```

where:

- P is the number of pruning events.
- S is the number of symmetry eliminations.
- D is the number of discarded beam candidates.
- V_s is the number of considered valid
  constructive states, including the root.

Local transformation attempts are excluded
from this denominator.

This metric measures the observed reduction
during constructive search rather than the
fraction of the complete theoretical
exponential search space.

### 19.8. Convergence

The solver records improvements in its best
contact score together with their timestamps.

These records are used to generate energy
convergence graphs.

The convergence analysis includes:

- Improvement of the best solution over time.
- Time required to discover the final best score.
- Comparison of optimization progress.

### 19.9. Scalability

Scalability is evaluated by analyzing how
algorithm performance changes as protein
length increases.

The analysis considers:

- Solution quality.
- Runtime.
- Memory consumption.
- Explored states.
- Generated candidates.
- Search reduction.
- Convergence speed.

---

## 20. Experimental Results

All recorded experimental results are preserved
to support transparency and reproducibility.

### Final Benchmark Data

| Dataset | Description |
|---------|-------------|
| [Detailed Results](results/python_simplified/2s_3seeds_w100/detailed.csv) | Individual measurements for all 261 executions |
| [Performance Summary](results/python_simplified/2s_3seeds_w100/summary.csv) | Aggregated algorithm performance |
| [Scalability Analysis](results/python_simplified/2s_3seeds_w100/by_length.csv) | Performance grouped by protein length |
| [Convergence History](results/python_simplified/2s_3seeds_w100/convergence.csv) | Best-solution improvements over time |

Previous experimental results are also retained in:

```text
results/python_final/
```

The results under python_simplified represent
the benchmark of the current implementation.

### Main Experimental Observations

Branch and Bound provides systematic search
and optimality certification.

Its computational cost increases substantially
as the protein length increases.

Beam Search reduces the number of retained
configurations and provides fast constructive
solutions across different sequence lengths.

Hybrid Optimization extends constructive search
with additional local refinement.

Pivot transformations allow existing conformations
to be explored and improved without constructing
the protein again from the beginning.

The experimental results demonstrate the
relationship between:

- Solution quality.
- Computational cost.
- Search-space reduction.
- Memory consumption.
- Convergence.
- Scalability.

The hybrid strategy invests additional
computational effort in improving the structures
generated by Beam Search.

---

## 21. Correctness and Automated Testing

The project includes automated tests for
the core optimization components.

The test suite contains 25 tests covering:

- Protein representation.
- Amino acid conversion.
- Structural validity.
- Collision detection.
- Energy evaluation.
- Mathematical upper bounds.
- Branch and Bound.
- Beam Search.
- Hybrid Optimization.
- Optimization result consistency.

Run the tests using:

```bash
python -m pytest -q
```

During benchmark execution, each returned
structure is also validated independently.

The benchmark verifies:

- Structural validity.
- Consistency of the contact score.
- Consistency of the energy function.
- Mathematical bound correctness.
- Candidate statistics.
- Search reduction measurements.

All recorded structures in the final benchmark
passed structural validation.

---

## 22. Using the Solver Directly

The optimization engine can be used
independently of the graphical application.

```python
from src.algorithms.solver import solve

result = solve(
    sequence="HPHPPHHPHPPHPHHPPHPH",
    algorithm="HYBRID",
    seconds=2.0,
    beam_width=100,
    seed=42
)

print("Contacts:", result.contacts)
print("Energy:", result.energy)
print("Runtime:", result.seconds)
print("Upper bound:", result.certified_upper)
print("Optimal:", result.optimal)
print("Coordinates:", result.protein.coords)
print("Search statistics:", result.stats)
```

### Supported Algorithm Identifiers

| Identifier | Algorithm |
|------------|-----------|
| EXACT | Branch and Bound |
| BEAM | Beam Search |
| HYBRID | Beam Search + Pivot Local Search |

The solver internally uses normalized energy
with interaction strength equal to one.

---

## 23. Project Structure

```text
ProteinStructureOptimization/
│
├── src/
│   ├── __init__.py
│   ├── protein.py
│   ├── energy.py
│   ├── minwalk_bound.py
│   │
│   └── algorithms/
│       ├── __init__.py
│       └── solver.py
│
├── experiments/
│   ├── __init__.py
│   ├── benchmark.py
│   └── benchmark_literature.py
│
├── tests/
│   ├── test_algorithms.py
│   ├── test_bounds.py
│   ├── test_energy.py
│   └── test_protein.py
│
├── results/
│   ├── python_final/
│   │   └── 2s_3seeds_w100/
│   │
│   └── python_simplified/
│       └── 2s_3seeds_w100/
│           ├── detailed.csv
│           ├── summary.csv
│           ├── by_length.csv
│           └── convergence.csv
│
├── docs/
│   └── Protein2D.pdf
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

### Component Responsibilities

| Component | Responsibility |
|-----------|----------------|
| protein.py | Protein representation, conversion and validation |
| energy.py | Independent energy and contact evaluation |
| minwalk_bound.py | Mathematical contact upper bounds |
| solver.py | Exact, heuristic and hybrid optimization |
| benchmark.py | Experimental execution and measurements |
| benchmark_literature.py | Literature reference sequences |
| app.py | Interactive execution and visualization |
| tests/ | Automated correctness verification |
| results/ | Recorded experimental measurements |
| docs/ | Academic documentation |

The implementation is intentionally organized
around a small number of components to maintain
clarity and separation of responsibilities.

---

## 24. Technologies

| Technology | Purpose |
|------------|---------|
| Python | Algorithm implementation |
| Streamlit | Interactive application |
| Pandas | Experimental data analysis |
| Matplotlib | Structure and convergence visualization |
| Graphviz | Algorithm architecture visualization |
| psutil | Process memory measurement on Windows |
| tracemalloc | Live Python memory profiling |
| pytest | Automated testing |

External libraries are used for visualization,
data processing, performance measurement and
automated testing.

The optimization algorithms and mathematical
evaluation functions are implemented directly
in Python.

---

## 25. Academic Documentation

The academic report provides a detailed
explanation of:

- Mathematical problem formulation.
- Protein representation.
- Energy evaluation.
- Mathematical upper bounds.
- Algorithm design.
- Search-space reduction.
- Computational complexity.
- Experimental methodology.
- Performance tables and graphs.
- Critical evaluation of results.

[Academic Project Report (PDF)](docs/Protein2D.pdf)

---

## 26. Research Foundations

Giaquinta, E., and Pozzi, L. (2013).

*An effective exact algorithm and a new upper bound
for the number of contacts in the hydrophobic-polar
two-dimensional lattice model.*

https://pubmed.ncbi.nlm.nih.gov/23899013/

This research provides the mathematical foundation
for the MINWALK-inspired geometric contact bound.

The project combines this mathematical concept
with independently implemented exact, heuristic
and local optimization strategies.

---

## 27. Conclusion

This project demonstrates how different algorithmic
strategies can address a computationally challenging
combinatorial optimization problem.

Branch and Bound provides systematic exploration,
mathematical pruning and optimality certification.

Beam Search improves scalability through selective
retention of promising configurations.

Hybrid Optimization combines efficient constructive
search with local structural refinement.

The central contribution of the project is the
implementation and experimental comparison of
these approaches within a shared computational
framework.

The results provide insight into the relationship
between solution quality, computational complexity,
search-space reduction, runtime, memory consumption
and scalability.

The project demonstrates that effective algorithm
design requires not only generating high-quality
solutions, but also understanding and controlling
the computational resources required to obtain them.
