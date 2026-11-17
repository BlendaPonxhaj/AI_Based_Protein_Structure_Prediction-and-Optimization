# Direct Engine Comparison

All algorithms were rerun using identical sequences, seeds and time allowances.

| Algorithm | Ratio to UB | Mean gap | Mean wall | Overruns |
|---|---:|---:|---:|---:|
| PythonFast | 87.51% | 4.43 | 1.596s | 0/54 |
| CppOriginal | 88.16% | 4.24 | 1.503s | 1/54 |
| CppSparse | 88.58% | 4.06 | 1.511s | 0/54 |

## C++ Sparse versus baselines

- Against PythonFast: 9 wins, 8 ties, 1 losses.
- Against CppOriginal: 6 wins, 12 ties, 0 losses.

## Results by sequence length

| N | Python Fast | C++ Original | C++ Sparse |
|---:|---:|---:|---:|
| 20 | 85.93% | 85.93% | 85.93% |
| 40 | 87.49% | 87.49% | 87.49% |
| 60 | 94.94% | 96.09% | 96.09% |
| 80 | 86.47% | 88.61% | 89.05% |
| 100 | 83.75% | 84.18% | 85.02% |
| 120 | 86.49% | 86.69% | 87.89% |

## Notes

- All three algorithms are heuristic beam searches.
- Reaching a valid upper bound proves optimality.
- A nonzero gap does not prove suboptimality.
- Each algorithm receives a separate time budget.
- C++ execution time includes subprocess startup.
- Python is timed inside the running interpreter.
- Numeric seeds do not imply identical random paths.
- Deadlines are soft; overruns are recorded.
- These are development sequences, not a new holdout.
- RAM is evaluated separately.
