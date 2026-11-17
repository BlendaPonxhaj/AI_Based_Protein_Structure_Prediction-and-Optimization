# Evaluation of C++ Sparse Beam + Branch-and-Bound

- Runs: 54 (6 lengths, 3 sequences/length, 3 repeats)
- Width: 300; nominal wall-time allowance: 2.0s; native budget: 1.900s
- Average contact-to-upper-bound ratio: **88.65%**
- Average gap to parity upper bound: **4.04 contacts**
- Average wall time: **1.515s**; overruns: **0/54**
- Bound hits (certified optimum): **12/54**
- Maximum observed process RAM: **8.59 MB**

The parity upper bound is not always achievable. A nonzero gap does not prove suboptimality.
The search uses Beam truncation; it is not an exact optimization algorithm.
A bound hit certifies optimum only if the upper bound and energy implementations are correct.
Peak RAM is sampled process working-set memory, not an exact allocation bound.
Randomly generated sequences are not a replacement for standard literature benchmarks.

## By sequence length

| N | Ratio to UB | Mean gap | Mean wall time | Bound hits / runs |
|---:|---:|---:|---:|---:|
| 20 | 85.93% | 1.33 | 1.279s | 3/9 |
| 40 | 87.49% | 3.33 | 1.330s | 3/9 |
| 60 | 96.09% | 1.33 | 1.316s | 3/9 |
| 80 | 89.49% | 3.78 | 1.324s | 3/9 |
| 100 | 85.02% | 6.56 | 1.921s | 0/9 |
| 120 | 87.89% | 7.89 | 1.922s | 0/9 |
