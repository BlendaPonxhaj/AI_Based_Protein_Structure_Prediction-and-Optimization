
# AI-Based Protein Structure Prediction and Optimization

## 1. Project Overview

Protein folding is a computationally challenging problem because
the number of possible conformations grows exponentially with
the length of the protein sequence.

This project investigates how different search and optimization
algorithms can efficiently explore this solution space and
identify high-quality protein conformations.

The protein folding problem is formulated using the
two-dimensional Hydrophobic-Polar (HP) lattice model.

Three algorithmic approaches are implemented:

- Branch and Bound
- Beam Search
- Hybrid Optimization using Beam Search and Replica Exchange
  Monte Carlo (REMC)

The project focuses on algorithm design, search-space reduction,
computational complexity, solution quality and experimental
performance.

All optimization algorithms are implemented in pure Python,
without external protein-folding libraries, optimization engines,
C++ implementations or Numba acceleration.

---

## 2. Project Objectives

The main objectives are to:

- Convert amino acid sequences into a computational representation.
- Generate and validate possible protein conformations.
- Define an energy function for evaluating candidate structures.
- Implement exact, heuristic and hybrid optimization approaches.
- Reduce the exponential search space.
- Improve candidate structures through local transformations.
- Balance exploration and exploitation.
- Investigate the effect of increasing protein length.
- Compare theoretical complexity with experimental performance.
- Evaluate solution quality, runtime, memory and convergence.

---

## 3. Installation and Execution

### Requirements

- Python 3.10 or newer
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
python -m streamlit run app.py
```

The application provides an interactive environment for protein
optimization, structure visualization and algorithm comparison.

### Run automated tests

```bash
python -m pytest -q
```

### Reproduce the final benchmark

```bash
python -m experiments.benchmark --seconds 2 --repeats 10 --width 300
```

---

## 4. Protein Representation

### Hydrophobic-Polar Model

The HP model simplifies the amino acid alphabet into two groups:

| Symbol | Meaning |
|--------|---------|
| H | Hydrophobic amino acid |
| P | Polar amino acid |

The application accepts either a standard amino acid sequence
or an existing HP sequence.

The implemented classification maps the following amino acids
to H:

```text
A C F I L M V W Y
```

The remaining standard amino acids are mapped to P.

This classification is a simplified modeling assumption rather
than a complete biochemical representation.

### Two-Dimensional Lattice

Each residue is represented by an integer coordinate:

```math
S = (p_1, p_2, ..., p_n)
```

where:

```math
p_i = (x_i, y_i)
```

Each residue can occupy one of four neighboring lattice positions:

- Up
- Down
- Left
- Right

### Structural Constraints

A valid protein conformation must satisfy two conditions.

**No overlapping residues:**

```math
p_i \neq p_j \quad \text{for } i \neq j
```

**Consecutive residues must remain connected:**

```math
|x_i-x_{i+1}|+|y_i-y_{i+1}|=1
```

Configurations that violate these constraints are rejected.

The resulting structure is a self-avoiding walk on a
two-dimensional square lattice.

The implementation supports sequences containing between
3 and 200 residues.

---

## 5. Energy Function

The objective is to minimize the energy of a protein conformation
by maximizing favorable hydrophobic interactions.

A favorable H-H contact occurs when two hydrophobic residues:

- Occupy neighboring lattice positions.
- Are not consecutive in the original protein sequence.

The energy function is defined as:

```math
E(S)=-\varepsilon C_{HH}(S)
```

where:

- S is a valid protein conformation.
- C_HH(S) is the number of non-consecutive H-H contacts.
- ε is the positive interaction strength.

The default interaction strength is 1.

### Example

Consider the sequence HHHH arranged in a square:

```text
H1 ─── H2
│       │
H4 ─── H3
```

The consecutive chain connections are:

```text
H1-H2, H2-H3, H3-H4
```

The additional contact between H1 and H4 contributes to the
energy because these residues are not consecutive.

Therefore:

```text
H-H contacts = 1
Energy = -1
```

A more negative energy represents a better solution under
the HP model.

Overlapping and disconnected structures are rejected instead
of receiving an energy penalty.

### Configurable Interaction Strength

The application allows the interaction strength to be adjusted.

| Contacts | Interaction strength | Energy |
|----------|----------------------|--------|
| 10 | 0.5 | -5 |
| 10 | 1.0 | -10 |
| 10 | 2.0 | -20 |

Positive interaction strengths scale the reported energy
without changing the ordering of candidate solutions.

The optimization algorithms operate in normalized contact
units, including the REMC temperature schedule.

---

## 6. Search Space and Computational Challenge

A residue can theoretically be placed in four neighboring
positions.

After fixing the initial direction, returning immediately to
the previous occupied position is invalid, leaving at most
three possible continuations at each construction step.

Consequently, the number of candidate conformations has an
exponential upper bound:

```math
O(3^n)
```

Many of these candidates are invalid because of collisions
or structural constraints.

Nevertheless, exhaustive enumeration becomes computationally
impractical as protein length increases.

The implemented algorithms address this challenge through
pruning, mathematical bounds, selective exploration and
probabilistic optimization.

---

## 7. Mathematical Upper Bound

The implementation uses a MINWALK-inspired upper bound to
estimate the maximum possible number of H-H contacts.

This is a mathematical bound rather than a separate
protein-folding algorithm.

Two complementary bounds are calculated.

### 7.1. Parity-Based Contact Bound

A square lattice has a checkerboard structure.

Every movement between neighboring lattice positions changes
the parity of the current position.

Consequently, a non-consecutive H-H contact can only occur
between residues with opposite sequence-index parity.

An internal hydrophobic residue has at most two available
non-bonded neighboring positions, while a terminal residue
has at most three.

The contact capacities are calculated separately for even
and odd sequence indices.

The parity bound is:

```math
U_{\text{parity}}=\min(C_{\text{even}},C_{\text{odd}})
```

### 7.2. Geometric Bound

The geometric bound considers the maximum contact capacity
and minimum boundary requirements of a compact lattice
configuration.

```math
U_{\text{geometry}}
=
\max\left(
0,
2m-b-\left\lceil\sqrt{4(m+s)}\right\rceil
\right)
```

where:

- m is the number of hydrophobic residues.
- b is the number of consecutive H-H chain bonds.
- s is the number of H-P-H patterns.

### 7.3. Combined Upper Bound

The final contact bound is:

```math
U=\min(U_{\text{parity}},U_{\text{geometry}})
```

Combining these bounds provides a tighter theoretical limit.

The upper bound is used for:

- Assessing solution quality.
- Terminating search when the bound is reached.
- Certifying optimal solutions.
- Supporting search-space reduction.

If a valid conformation reaches the upper bound, no better
conformation can exist under the chosen model.

However, the upper bound is not necessarily achievable for
every sequence.

---

## 8. Implemented Algorithms

### 8.1. Branch and Bound

Branch and Bound is the exact optimization approach.

It explores protein conformations using Depth-First Search
and backtracking.

The algorithm constructs the protein incrementally,
maintaining the current conformation and its contact score.

#### Workflow

1. Initialize the first two residues.
2. Generate possible neighboring positions.
3. Reject occupied positions.
4. Eliminate symmetric configurations.
5. Estimate the maximum achievable score of the current branch.
6. Prune branches that cannot improve the best solution.
7. Explore promising moves first.
8. Update the best complete valid conformation.
9. Backtrack and continue the search.

#### Simplified Pseudocode

```text
BranchAndBound(state):

    if time budget is exhausted:
        return

    if best solution reaches global upper bound:
        return

    if state is complete:
        update best solution
        return

    if branch upper bound <= best score:
        prune branch
        return

    generate valid neighboring positions
    order moves by contact gain

    for each move:
        extend state
        BranchAndBound(state)
        undo move
```

#### Search Optimizations

- Depth-first traversal.
- In-place backtracking.
- Incremental contact evaluation.
- Symmetry reduction.
- Parity-based branch bounds.
- Branch ordering.
- Trapped-chain detection.

#### Advantages

- Can prove global optimality.
- Uses relatively little auxiliary memory.
- Provides an exact baseline for algorithm comparison.

#### Limitations

The worst-case running time remains exponential.

For large proteins, the algorithm may exhaust its execution
budget before exploring enough promising configurations.

When terminated by the time budget, it returns the best valid
solution found without necessarily proving optimality.

---

### 8.2. Beam Search

Beam Search is a heuristic constructive search algorithm.

Instead of retaining every possible partial conformation,
it maintains only a limited number of promising candidates.

This number is called the beam width, denoted by B.

#### Workflow

1. Initialize the first two residues.
2. Expand the retained partial conformations.
3. Reject invalid positions.
4. Calculate the contact score of each candidate.
5. Rank the candidates.
6. Retain at most B promising candidates.
7. Repeat until complete conformations are generated.

#### Simplified Pseudocode

```text
BeamSearch(sequence, B):

    beam = initial configuration

    for each remaining residue:

        candidates = expand(beam)

        reject invalid candidates
        rank candidates by contact score

        beam = best B candidates

        if time budget is exhausted:
            stop

    return best complete solution
```

Randomized tie-breaking provides diversity among candidates
with equal contact scores.

#### Effect of Beam Width

| Beam width | Effect |
|------------|--------|
| Small | Faster search with less diversity |
| Large | More exploration with greater computational cost |

A larger beam width may improve solution quality, but does
not guarantee a better result under a fixed time budget.

#### Advantages

- Avoids exhaustive exploration.
- Provides good scalability.
- Produces useful initial solutions quickly.

#### Limitations

Promising conformations may be discarded before their future
contacts become apparent.

Unlike complete Branch and Bound search, Beam Search does not
generally guarantee an optimal solution.

---

### 8.3. Hybrid Optimization

The hybrid algorithm combines constructive search with
probabilistic refinement.

Its main components are:

- Beam Search.
- Forward and reverse construction.
- Anchored Beam Search.
- Pivot transformations.
- Replica Exchange Monte Carlo.

The purpose is to obtain promising initial conformations
and subsequently improve them through a more diverse
optimization process.

The hybrid approach addresses two limitations of ordinary
Beam Search:

1. Early elimination of potentially useful configurations.
2. Limited ability to improve already completed structures.

---

## 9. Hybrid Algorithm Architecture

```mermaid
flowchart TD
    A[Protein Sequence] --> B[HP Representation]
    B --> C[Calculate Contact Upper Bound]
    C --> D[Initial Beam Search]

    D --> E{Anchored Search Eligible?}
    E -->|Yes| F[Anchored Beam Search]
    E -->|No| G[Forward and Reverse Beam Restarts]
    F --> G

    G --> H[Initial Candidate Structures]
    H --> I{Upper Bound Reached?}

    I -->|Yes| N[Return Certified Solution]
    I -->|No| J[Initialize 16 REMC Replicas]

    J --> K[Pivot Transformation]
    K --> L[Validity and Metropolis Evaluation]
    L --> M[Replica Exchange]

    M --> O{Budget or Upper Bound Reached?}
    O -->|No| K
    O -->|Yes| P[Return Best Valid Structure]
```

The constructive phase uses up to 60% of the nominal
execution budget.

Anchored search is attempted within the earlier portion of
that budget when the sequence satisfies its eligibility
conditions.

REMC uses the remaining available time.

The algorithm may terminate earlier if the mathematical
upper bound is reached.

---

## 10. Forward and Reverse Beam Search

Ordinary Beam Search constructs the protein from its first
residue toward its last residue.

However, the quality of partial solutions depends on the
construction direction.

A configuration discarded during forward construction may
be retained when the sequence is constructed in reverse.

The hybrid algorithm therefore performs multiple constructive
searches using forward and reverse sequence directions.

Reversed conformations are converted back into the original
residue order before evaluation.

This strategy:

- Introduces structural diversity.
- Reduces dependence on a single construction direction.
- Generates multiple starting structures for REMC.
- Improves exploration without exhaustive enumeration.

---

## 11. Anchored Beam Search

Anchored Beam Search is an additional constructive strategy
that builds the protein from both terminal residues.

Instead of extending the chain from only one endpoint,
the algorithm initializes both endpoints and constructs
partial conformations toward the middle.

### Eligibility

The implemented strategy is applied selectively to sequences:

- With lengths between 31 and 64 residues.
- With at least 9 hydrophobic residues in the first 12 positions.
- With at least 9 hydrophobic residues in the final 12 positions.

These conditions target sequences where interactions between
hydrophobic terminal regions may be particularly useful.

They are heuristic design choices rather than universal
protein-folding rules.

### Construction

```text
Forward construction:

Start --------------------------> End


Anchored construction:

Start ------------> <------------ End
```

During construction, candidates are evaluated using:

- Existing H-H contacts.
- Hydrophobic compactness.
- Distance between unfinished chain endpoints.
- Randomized ranking variation.

The algorithm also checks whether the remaining chain length
is sufficient to connect the two partial conformations.

### Advantages

Anchored construction can discover contacts between distant
sequence regions that ordinary forward construction may miss.

It provides alternative initial structures for the REMC phase.

### Limitations

The endpoint placement and eligibility rules restrict the
configurations considered.

Therefore, it is a heuristic strategy and does not guarantee
global optimality.

---

## 12. Replica Exchange Monte Carlo (REMC)

### 12.1. Motivation

Local Search attempts to improve a solution by modifying
its current configuration.

However, accepting only improving transformations can cause
the algorithm to become trapped in a local optimum.

A local optimum is a solution that cannot be improved using
the currently available transformations, even though a better
solution may exist elsewhere in the search space.

REMC addresses this limitation by maintaining multiple
candidate conformations at different temperatures.

It combines local exploration with probabilistic exchanges
between replicas.

### 12.2. Replicas

A replica represents a current protein conformation associated
with a fixed temperature.

The implementation maintains 16 replicas.

Initial conformations are obtained from the constructive
search phase and assigned to the replicas.

Each replica maintains its own current configuration and
contact score.

The best solution discovered across all replicas is stored
separately.

Therefore, accepting a worse current solution does not destroy
the best solution found so far.

### 12.3. Temperature Schedule

Temperatures are distributed geometrically between
0.25 and 2.80:

```math
T_i=0.25
\left(\frac{2.80}{0.25}\right)^{i/15}
```

for i = 0, 1, ..., 15.

Low-temperature replicas favor exploitation.

They strongly prefer configurations with better contact scores.

High-temperature replicas favor exploration.

They are more likely to accept temporarily worse configurations
and investigate alternative regions of the search space.

The number of replicas and temperature range are implementation
parameters, not theoretically optimal values.

### 12.4. Pivot Transformation

A pivot transformation selects a residue as a rotation point.

The remaining segment of the protein is rotated by:

- 90 degrees.
- 180 degrees.
- 270 degrees.

The unchanged prefix remains fixed.

The resulting candidate must satisfy all structural constraints.

If the transformation creates overlapping residues or an invalid
chain, the candidate is rejected.

Pivot transformations allow substantial structural changes
without reconstructing the complete protein from the beginning.

### 12.5. Metropolis Acceptance

Let:

- C_old be the current contact score.
- C_new be the candidate contact score.
- T be the temperature of the replica.

The contact difference is:

```math
\Delta C=C_{\text{new}}-C_{\text{old}}
```

The acceptance probability is:

```math
P_{\text{accept}}
=
\min\left(1,e^{\Delta C/T}\right)
```

A candidate with an equal or better contact score is accepted.

A candidate with a worse score may still be accepted with
a temperature-dependent probability.

For example, losing one H-H contact gives:

```math
P=e^{-1/T}
```

At low temperatures, this probability is small.

At high temperatures, the probability increases.

This mechanism helps replicas escape local optima.

### 12.6. Replica Exchange

After local search sweeps, neighboring temperature replicas
may exchange their current conformations.

The implementation performs 16 local attempts per replica
during a complete sweep.

For replicas i and j with temperatures T_i and T_j and
contact scores C_i and C_j, the exchange probability is:

```math
P_{\text{exchange}}
=
\min\left(
1,
e^{(1/T_i-1/T_j)(C_j-C_i)}
\right)
```

An accepted exchange swaps the current conformations while
the temperature positions remain fixed.

This allows promising structures discovered at higher
temperatures to be refined at lower temperatures.

It also allows configurations from lower temperatures to
move into more exploratory search conditions.

### 12.7. REMC Pseudocode

```text
REMC(initial structures, upper bound, deadline):

    initialize 16 replicas
    assign temperatures
    store best known structure

    while time remains:

        for each replica:

            repeat 16 times:

                generate pivot transformation

                if candidate is invalid:
                    reject candidate
                    continue

                evaluate candidate contacts

                accept candidate according to
                the Metropolis probability

                update global best solution
                if an improvement is found

                if global upper bound is reached:
                    return best solution

        for each neighboring replica pair:

            calculate exchange probability

            if exchange is accepted:
                swap current conformations

    return best solution
```

### 12.8. Why REMC?

Compared with ordinary greedy Local Search, REMC provides:

- Multiple candidate structures.
- Different levels of exploration.
- Probabilistic acceptance of worse configurations.
- Information exchange between temperature levels.
- Reduced dependence on a single initial solution.
- Improved ability to escape local optima.

REMC is still a stochastic heuristic.

It does not guarantee global optimality within a finite
execution budget unless the discovered solution reaches
a valid mathematical upper bound.

Although REMC is also known as parallel tempering, the
replicas in this implementation are processed sequentially
in pure Python.

---

## 13. Search-Space Reduction Techniques

| Technique | Purpose |
|-----------|---------|
| Collision detection | Reject overlapping residue placements |
| Fixed initial direction | Remove rotationally equivalent starting configurations |
| Reflection symmetry | Avoid equivalent mirrored conformations |
| Branch pruning | Eliminate branches unable to improve the best score |
| Branch ordering | Explore promising moves earlier |
| Trapped-chain detection | Reject partial structures that cannot continue |
| Beam width | Limit the number of retained candidates |
| Global upper bound | Stop search when optimality is certified |
| Anchored construction | Explore alternative folding patterns |
| Multi-start construction | Reduce dependence on one initial search |
| REMC | Improve exploration beyond local optima |

Exact pruning removes branches that cannot produce a better
solution according to a valid mathematical bound.

Heuristic elimination, such as beam truncation, may discard
configurations that could have produced better solutions.

This distinction is important when comparing exact and
heuristic algorithms.

---

## 14. Data Structures

The implementation uses lightweight Python data structures.

| Data structure | Usage |
|----------------|-------|
| Tuple | Immutable protein coordinates |
| List | Backtracking paths and candidate collections |
| Set | Occupied lattice positions |
| Frozenset | Immutable occupied positions in beam states |
| Dictionary | Coordinate lookup and search statistics |
| Dataclass | Protein and optimization result representation |

Hash-based collections provide average constant-time
membership checks.

This is particularly useful for detecting collisions and
evaluating neighboring hydrophobic residues.

Branch and Bound modifies and restores its current path
during backtracking.

Beam Search stores independent partial conformations.

REMC stores complete conformations associated with
temperature positions.

---

## 15. Computational Complexity

Let:

- n be the protein length.
- B be the maximum beam width.
- R be the number of constructive search passes.
- T be the total number of local transformation attempts.
- K be the number of REMC replicas.

The current implementation uses K = 16.

### Complexity Summary

| Algorithm | Time Complexity | Auxiliary Space |
|-----------|-----------------|-----------------|
| Branch and Bound | O(3^n) | O(n) |
| Beam Search | O(Bn² + nB log B) | O(Bn) |
| Hybrid | O(R(Bn² + nB log B) + Tn) | O((B + K)n) |

The analysis assumes average constant-time hash operations.

### Branch and Bound

At each depth, at most three non-backtracking directions
can be considered.

Therefore, the worst-case number of explored states grows
exponentially with protein length.

Depth-first traversal requires storing the current path,
occupied positions and recursion information.

Pruning improves practical performance but does not remove
the exponential worst-case complexity.

### Beam Search

Beam Search retains at most B partial conformations.

Each retained state may generate a constant number of
neighboring candidates.

Candidate ordering costs O(B log B) per construction level.

Copying and processing coordinate paths and occupied-position
collections may require O(n) work per retained state.

Across n construction levels, this produces:

```math
O(Bn^2+nB\log B)
```

The retained conformations require O(Bn) auxiliary space.

### Hybrid Algorithm

The hybrid algorithm performs R constructive search passes,
followed by REMC refinement.

Each pivot transformation and full contact evaluation may
require O(n) work.

For T local attempts, the local refinement cost is:

```math
O(Tn)
```

Neighboring replica exchanges use constant-time state
reference swaps. Their aggregate cost is covered by the
number of local attempts under the implemented sweep schedule.

Combining the constructive and refinement phases gives:

```math
O(R(Bn^2+nB\log B)+Tn)
```

The retained beam states and K replicas require:

```math
O((B+K)n)
```

The number of retained initial seed structures is bounded
by a constant in this implementation.

These expressions describe algorithmic work and storage.
Actual execution is also restricted by the time budget.

---

## 16. Application Inputs

The Streamlit application supports:

| Parameter | Description |
|-----------|-------------|
| Protein sequence | Standard amino acids or HP sequence |
| Sequence preset | Custom input or literature benchmark |
| Protein length | Automatically calculated from the sequence |
| Algorithms | Selected optimization approaches |
| Time budget | Nominal maximum runtime per algorithm |
| Beam width | Maximum retained beam states |
| Interaction strength | Positive energy scaling factor |
| Random seed | Controls randomized search decisions |
| Memory profiling | Optional measurement of Python allocations |

The protein length is derived automatically to avoid
inconsistency between the declared length and actual sequence.

The execution budget applies individually to each algorithm.

---

## 17. Application Outputs

The system provides:

- Predicted protein conformation.
- Two-dimensional residue coordinates.
- Final energy.
- Number of H-H contacts.
- Certified contact upper bound.
- Structural validity.
- Optimality status.
- Execution time.
- Time required to discover the best solution.
- Number of explored nodes.
- Generated, valid and invalid candidates.
- Pruned and discarded states.
- Local search attempts and improvements.
- Replica exchange statistics.
- Observed search-space reduction.
- Memory consumption.
- Graphical algorithm comparison.

### Application Sections

| Section | Purpose |
|---------|---------|
| Protein Structure | Visualize the final conformation |
| Live Comparison | Compare selected algorithms interactively |
| Benchmark Results | Analyze recorded experimental results |
| Algorithm Architecture | Explain workflows and complexity |

### Visualization

The protein visualization uses:

- Red residues for hydrophobic amino acids.
- Blue residues for polar amino acids.
- Gray lines for consecutive chain connections.
- Green dashed lines for favorable non-consecutive H-H contacts.

---

## 18. Experimental Methodology

The experimental evaluation investigates both solution
quality and computational efficiency.

Two categories of protein sequences are used.

### Literature Dataset

The literature dataset contains 11 established HP benchmark
sequences with published reference contact scores.

These sequences allow the discovered solutions to be
compared with known reference results.

### Synthetic Dataset

The synthetic dataset contains 18 generated sequences.

Protein lengths:

```text
10, 20, 40, 80, 100, 200
```

Hydrophobic residue proportions:

```text
30%, 50%, 70%
```

One synthetic sequence is generated for each combination
of length and hydrophobic proportion.

Synthetic sequence generation uses a fixed seed of 2026.

This allows the same synthetic inputs to be reproduced.

### Final Experimental Configuration

| Parameter | Value |
|-----------|-------|
| Literature sequences | 11 |
| Synthetic sequences | 18 |
| Total sequences | 29 |
| Algorithms | 3 |
| Seeds per sequence | 10 |
| Nominal time budget | 2 seconds per algorithm |
| Beam width | 300 |
| Interaction strength | 1 |
| REMC replicas | 16 |

The total number of recorded executions is:

```text
29 sequences × 3 algorithms × 10 seeds = 870 executions
```

Each algorithm is evaluated using the same sequences
and corresponding random seeds.

Each benchmark execution runs in a separate process.

The algorithms receive the same nominal time budget,
but their actual execution times may differ because of
early termination or completion of constructive search.

---

## 19. Evaluation Metrics

### Solution Quality

Measured using the final H-H contact score and energy.

A higher contact score and lower energy represent better
solutions within the HP model.

### Upper Bound Ratio

```math
Q_{\text{bound}}=\frac{C_{\text{found}}}{U}
```

This measures the discovered contact score relative to
the mathematical upper bound.

A ratio of one certifies optimality.

When the upper bound is zero, the ratio is defined as one
because no positive contact score is possible.

### Reference Ratio

```math
Q_{\text{reference}}
=
\frac{C_{\text{found}}}{C_{\text{reference}}}
```

This compares the discovered contact score with a published
reference value.

It is only available for sequences with reference results.

A matching reference score does not independently prove
optimality unless the reference itself is certified optimal.

Neither ratio represents biological prediction accuracy.

### Execution Time

Measures the actual time required by the solver.

The execution budget is a stopping condition rather than
a mandatory execution duration.

### Memory Consumption

Recorded benchmarks report peak process RAM.

Optional live profiling measures peak Python allocations
using tracemalloc in a separate execution.

These measurements represent different memory quantities
and should not be compared directly.

Memory profiling introduces computational overhead and may
change the amount of search completed within the time budget.

### Search Statistics

The implementation records:

- Explored nodes.
- Generated candidates.
- Valid and invalid candidates.
- Pruned branches.
- Symmetry eliminations.
- Discarded beam candidates.
- Complete configurations.
- Local attempts and improvements.
- Replica exchange attempts and accepted exchanges.

Generated candidates may include both partial structures
and local transformation proposals.

### Observed Search Reduction

The constructive search reduction metric is calculated as:

```math
R_{\text{search}}
=
\frac{P+S+D}{V_s}\times100
```

where:

- P represents pruning events.
- S represents symmetry eliminations.
- D represents discarded beam candidates.
- V_s represents considered valid constructive states,
  including search roots.

REMC local attempts are excluded from the denominator.

This metric describes observed search reduction during
execution. It is not the fraction of the complete theoretical
exponential search space eliminated.

### Convergence

The solver records improvements in its best-known contact
score over time.

These records are used to construct energy convergence
graphs and measure the time required to discover the final
best solution.

### Scalability

Scalability is evaluated by analyzing how runtime,
memory consumption, solution quality and search statistics
change as the protein length increases.

---

## 20. Benchmark Results

All experimental data is retained to support transparent
and reproducible algorithm comparison.

| Dataset | Description |
|---------|-------------|
| [Detailed Results](results/final/2s_10seeds_w300/detailed.csv) | Individual measurements for all 870 executions |
| [Performance Summary](results/final/2s_10seeds_w300/summary.csv) | Aggregated algorithm performance |
| [Scalability Analysis](results/final/2s_10seeds_w300/by_length.csv) | Performance grouped by sequence length |
| [Convergence History](results/final/2s_10seeds_w300/convergence.csv) | Best-solution improvements over time |

The results can also be explored interactively through
the Streamlit application.

### Main Experimental Observations

Branch and Bound provides exactness and optimality
certification, but its exponential search limits the
quality of solutions found for long sequences under
restricted execution budgets.

Beam Search provides fast constructive solutions and
scales more effectively to longer sequences.

The hybrid approach achieves stronger average solution
quality by combining diverse constructive searches with
probabilistic structural refinement.

However, the hybrid algorithm requires additional
computational work and memory compared with a single
Beam Search pass.

The experiments demonstrate a trade-off between solution
quality, computational cost and search efficiency.

The measured hybrid improvements cannot be attributed
exclusively to REMC because the hybrid also includes
multi-start and anchored construction techniques.

---

## 21. Correctness and Testing

The automated test suite covers:

- Protein representation.
- Sequence conversion.
- Structural validity.
- Energy evaluation.
- Mathematical contact bounds.
- Exact search correctness on small instances.
- Beam Search behavior.
- Anchored search.
- Pivot transformations.
- Replica Exchange Monte Carlo.
- Optimization result consistency.

The optimization framework also validates the final
structure and independently recalculates its energy
during benchmark execution.

The benchmark checks the consistency of:

- Contact scores.
- Mathematical upper bounds.
- Optimality certificates.
- Candidate statistics.
- Search reduction measurements.

Run the test suite with:

```bash
python -m pytest -q
```

---

## 22. Using the Solver Directly

The optimization engine can be used independently of
the graphical application.

```python
from src.algorithms.solver import solve

result = solve(
    sequence="HPHPPHHPHPPHPHHPPHPH",
    algorithm="HYBRID",
    seconds=2.0,
    beam_width=300,
    seed=1
)

print("Contacts:", result.contacts)
print("Energy:", result.energy)
print("Runtime:", result.seconds)
print("Upper bound:", result.certified_upper)
print("Optimal:", result.optimal)
print("Coordinates:", result.protein.coords)
print("Statistics:", result.stats)
```

The direct solver reports energy using normalized
interaction strength equal to one.

### Supported Algorithm Identifiers

| Identifier | Algorithm |
|------------|-----------|
| EXACT | Branch and Bound |
| BEAM | Beam Search |
| HYBRID | Beam Search and REMC |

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
│       ├── solver.py
│       ├── anchored.py
│       └── remc.py
│
├── experiments/
│   ├── __init__.py
│   ├── benchmark.py
│   └── benchmark_literature.py
│
├── tests/
│   ├── test_algorithms.py
│   ├── test_anchored.py
│   ├── test_bounds.py
│   ├── test_energy.py
│   ├── test_protein.py
│   └── test_remc.py
│
├── results/
│   └── final/
│       └── 2s_10seeds_w300/
│           ├── detailed.csv
│           ├── summary.csv
│           ├── by_length.csv
│           └── convergence.csv
│
├── docs/
│   └── ProteinOptimization.pdf
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

### Component Responsibilities

| Component | Responsibility |
|-----------|----------------|
| protein.py | Representation, conversion and validity checking |
| energy.py | Independent H-H contact energy evaluation |
| minwalk_bound.py | Mathematical upper bounds |
| solver.py | Algorithm orchestration, exact and beam search |
| anchored.py | Bidirectional anchored construction |
| remc.py | Probabilistic local refinement and replica exchanges |
| benchmark.py | Experimental execution and measurement |
| benchmark_literature.py | Literature reference sequences |
| app.py | Visualization and interactive comparison |

---

## 24. Technologies

| Technology | Purpose |
|------------|---------|
| Python | Algorithm implementation |
| Streamlit | Interactive application |
| Pandas | Experimental data analysis |
| Matplotlib | Protein and convergence visualization |
| Graphviz | Algorithm architecture visualization |
| psutil | Process memory measurement on Windows |
| pytest | Automated testing |

The external libraries support visualization, measurement
and testing.

The optimization algorithms themselves are implemented
directly in Python.

---

## 25. Academic Documentation

The complete academic report contains the mathematical
formulation, algorithm descriptions, complexity analysis,
experimental tables, graphs and critical evaluation.

[Academic Project Report (PDF)](docs/ProteinOptimization.pdf)

---

## 26. Research Foundations

1. Giaquinta, E., and Pozzi, L. (2013).

   An effective exact algorithm and a new upper bound for
   the number of contacts in the hydrophobic-polar
   two-dimensional lattice model.

   https://pubmed.ncbi.nlm.nih.gov/23899013/

2. Thachuk, C., Shmygelska, A., and Hoos, H. H. (2007).

   A replica exchange Monte Carlo algorithm for protein
   folding in the HP model.

   BMC Bioinformatics, 8, 342.

   https://doi.org/10.1186/1471-2105-8-342

These publications provide the research foundations for
the mathematical contact bound and replica exchange
optimization strategy.

The project implements its own simplified search framework
and does not claim to reproduce the complete algorithms
or experimental results of these publications.

---

## 27. Conclusion

This project demonstrates how exact search, heuristic
construction and probabilistic optimization can be
combined to address a computationally difficult
combinatorial problem.

Branch and Bound provides an exact baseline and
optimality certification.

Beam Search reduces the computational cost of exploring
large search spaces.

The hybrid approach extends constructive search with
diverse initial configurations and Replica Exchange
Monte Carlo refinement.

The central contribution is the implementation and
experimental comparison of these strategies within
a shared optimization framework.

Rather than focusing exclusively on the best energy
score, the project investigates the relationship between
solution quality, computational complexity, runtime,
memory consumption and scalability.

---

**Course:** Analysis of Algorithms

**Author:** Blenda Ponxhaj
