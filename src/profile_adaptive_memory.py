
"""Optional memory profiling; use separately from timed head-to-head experiments.

tracemalloc tracks peak Python allocations, not total operating-system RSS.
Its instrumentation also slows execution; do not mix these times with the
unprofiled timings in adaptive_fair_summary.csv.
"""
import argparse
import csv
from pathlib import Path
import tracemalloc
from data.sequences import SEQUENCES
from src.algorithms.adaptive_beam import run
from src.validation import is_valid


def profile(seconds: float = 0.5):
    rows = []
    for seq in SEQUENCES:
        tracemalloc.start()
        result = run(seq, seed=0, time_budget_s=seconds)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert is_valid(result.protein)
        row = {
            'length': len(seq),
            'energy': result.energy,
            'upper_bound_contacts': result.upper_bound_contacts,
            'peak_python_allocations_mb': round(peak / (1024 ** 2), 3),
            'measured_seconds_with_profiler': round(result.seconds, 4),
            'generated_partial_states': result.generated_partial_states,
            'beam_prune_rate': round(result.beam_prune_rate, 4),
        }
        rows.append(row)
        print(row, flush=True)
    folder = Path('results/optimized')
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / 'adaptive_memory_profile.csv'
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Saved:', output)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seconds', type=float, default=0.5)
    args = p.parse_args()
    profile(args.seconds)
