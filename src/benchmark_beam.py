
"""Reproducible benchmark for the additional beam-search algorithm.

Notes: Beam Search expands partial lattice walks; GA/SA counts are full energy
calculations. Do not treat those counts as equal-cost computation budgets.
"""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from data.sequences import SEQUENCES
from src.algorithms.beam_search import run
from src.visualization import plot_protein


FIELDS = [
    'length', 'seed', 'energy', 'contacts', 'upper_bound_contacts',
    'gap_contacts', 'bound_hit', 'seconds', 'restarts_completed',
    'expanded_partial_states', 'generated_partial_states',
    'valid_partial_states', 'invalid_overlap_candidates',
    'removed_by_beam', 'complete_valid_structures', 'beam_prune_rate'
]


def benchmark(repeats: int = 20, beam_width: int = 300, restarts: int = 12):
    if repeats < 1:
        raise ValueError('repeats must be >= 1')

    path = Path('results/optimized')
    path.mkdir(parents=True, exist_ok=True)
    rows = []

    for seq in SEQUENCES:
        best = None
        for seed in range(repeats):
            result = run(seq, seed=seed, beam_width=beam_width, restarts=restarts)
            if best is None or result.energy < best.energy:
                best = result

            rows.append({
                'length': len(seq),
                'seed': seed,
                'energy': result.energy,
                'contacts': -result.energy,
                'upper_bound_contacts': result.upper_bound_contacts,
                'gap_contacts': result.upper_bound_contacts + result.energy,
                'bound_hit': int(result.reached_upper_bound),
                'seconds': result.seconds,
                'restarts_completed': result.restarts_completed,
                'expanded_partial_states': result.expanded_partial_states,
                'generated_partial_states': result.generated_partial_states,
                'valid_partial_states': result.valid_partial_states,
                'invalid_overlap_candidates': result.invalid_overlap_candidates,
                'removed_by_beam': result.removed_by_beam,
                'complete_valid_structures': result.complete_valid_structures,
                'beam_prune_rate': result.beam_prune_rate,
            })

        assert best is not None
        plot_protein(best.protein, str(path / f'best_structure_n{len(seq)}.png'))
        print(
            f'Length {len(seq)}: best {best.energy}, '
            f'upper bound {-best.upper_bound_contacts}',
            flush=True
        )

    with (path / 'beam_detailed.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = []

    for length in sorted({row['length'] for row in rows}):
        group = [row for row in rows if row['length'] == length]

        entry = {
            'length': length,
            'beam_width': beam_width,
            'max_restarts': restarts,
            'runs': len(group),
            'best_energy': min(row['energy'] for row in group),
            'mean_energy': mean(row['energy'] for row in group),
            'std_energy': stdev(row['energy'] for row in group) if len(group) > 1 else 0.0,
            'upper_bound_contacts': group[0]['upper_bound_contacts'],
            'bound_hit_count': sum(row['bound_hit'] for row in group),
            'mean_seconds': mean(row['seconds'] for row in group),
            'mean_generated_partial_states': mean(row['generated_partial_states'] for row in group),
            'mean_invalid_overlap_candidates': mean(row['invalid_overlap_candidates'] for row in group),
            'mean_beam_pruned_states': mean(row['removed_by_beam'] for row in group),
            'mean_beam_prune_rate': mean(row['beam_prune_rate'] for row in group),
        }

        summary.append(entry)

    with (path / 'beam_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    # Compare solution quality, not equal computational budgets.
    try:
        import matplotlib.pyplot as plt
        from csv import DictReader

        baseline_path = Path('results/tables/fair_comparison_summary.csv')

        if baseline_path.exists():
            with baseline_path.open() as f:
                old = [
                    d for d in DictReader(f)
                    if d['algorithm'] == 'GA + Local Search'
                ]

            olds = {
                int(d['length']): -float(d['mean_energy'])
                for d in old
            }

            xs = [d['length'] for d in summary]

            fig, ax = plt.subplots(figsize=(8, 5))

            ax.plot(
                xs,
                [olds[x] for x in xs],
                'o-',
                label='Original GA + Local Search (630 evaluations)'
            )

            ax.plot(
                xs,
                [-d['mean_energy'] for d in summary],
                's-',
                label='New multi-start Beam Search'
            )

            ax.plot(
                xs,
                [d['upper_bound_contacts'] for d in summary],
                '^--',
                label='Loose theoretical upper bound'
            )

            ax.set(
                xlabel='Sequence length',
                ylabel='Mean / bound H-H contacts',
                title='Solution quality across fixed HP sequences'
            )

            ax.legend()
            ax.grid(alpha=.3)
            fig.tight_layout()
            fig.savefig(path / 'quality_comparison.png', dpi=170)
            plt.close(fig)

    except ImportError:
        pass

    print('\nNEW BEAM SEARCH SUMMARY (20 repetitions recommended)')

    for r in summary:
        print(
            f"n={r['length']} | best={r['best_energy']} | "
            f"mean={r['mean_energy']:.2f} | "
            f"hits={r['bound_hit_count']}/{r['runs']} | "
            f"time={r['mean_seconds']:.3f}s"
        )

    return rows, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--width', type=int, default=300)
    parser.add_argument('--restarts', type=int, default=12)

    args = parser.parse_args()

    benchmark(args.repeats, args.width, args.restarts)
