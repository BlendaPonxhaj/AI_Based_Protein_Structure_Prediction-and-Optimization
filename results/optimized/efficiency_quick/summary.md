# Evaluation of C++ Sparse Beam + Branch-and-Bound

- Runs: 18 (6 lengths, 3 sequences/length, 1 repeats)
- Width: 300; nominal wall-time allowance: 0.5s; native budget: 0.475s
- Average contact-to-upper-bound ratio: **88.29%**
- Average gap to parity upper bound: **4.22 contacts**
- Average wall time: **0.428s**; overruns: **12/18**
- Bound hits (certified optimum): **4/18**
- Maximum observed process RAM: **8.11 MB**

The parity upper bound is not always achievable. A nonzero gap does not prove suboptimality.
The search uses Beam truncation; it is not an exact optimization algorithm.
A bound hit certifies optimum only if the upper bound and energy implementations are correct.
Peak RAM is sampled process working-set memory, not an exact allocation bound.
Randomly generated sequences are not a replacement for standard literature benchmarks.

## By sequence length

| N | Ratio to UB | Mean gap | Mean wall time | Bound hits / runs |
|---:|---:|---:|---:|---:|
| 20 | 85.93% | 1.33 | 0.366s | 1/3 |
| 40 | 87.49% | 3.33 | 0.440s | 1/3 |
| 60 | 96.09% | 1.33 | 0.370s | 1/3 |
| 80 | 87.76% | 4.33 | 0.390s | 1/3 |
| 100 | 85.79% | 6.33 | 0.504s | 0/3 |
| 120 | 86.68% | 8.67 | 0.501s | 0/3 |
