# Direct Engine Comparison

All algorithms were rerun using identical sequences, seeds and time allowances.

| Algorithm | Ratio to UB | Mean gap | Mean wall | Overruns |
|---|---:|---:|---:|---:|
| PythonFast | 83.08% | 4.83 | 0.421s | 2/6 |
| CppOriginal | 87.62% | 3.83 | 0.385s | 4/6 |
| CppSparse | 87.62% | 3.83 | 0.344s | 4/6 |

## C++ Sparse versus baselines

- Against PythonFast: 5 wins, 1 ties, 0 losses.
- Against CppOriginal: 0 wins, 6 ties, 0 losses.

## Results by sequence length

| N | Python Fast | C++ Original | C++ Sparse |
|---:|---:|---:|---:|
| 40 | 82.12% | 87.49% | 87.49% |
| 80 | 84.04% | 87.76% | 87.76% |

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
