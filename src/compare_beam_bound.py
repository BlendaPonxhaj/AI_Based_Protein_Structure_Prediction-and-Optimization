
"""Compare classic Beam and Beam + Branch-and-Bound fairly by time."""

import argparse
import csv
import random
from pathlib import Path
from statistics import mean
from time import perf_counter

from data.sequences import SEQUENCES
from src.algorithms.beam_search import run as classic_run, contact_upper_bound
from src.algorithms.beam_branch_bound import run as bounded_run
from src.validation import is_valid


def make_cases(include_unseen=True):
    rows = [(f'project_n{len(s)}', s) for s in SEQUENCES]

    if include_unseen:
        rng = random.Random(2026)

        for length in (20, 30, 40, 50, 60, 80):
            for sample in range(2):
                s = ''.join(rng.choices('HP', k=length))
                rows.append((f'unseen_n{length}_{sample+1}', s))

    return rows


def classic_with_budget(sequence, seed, budget_s, width):
    started = perf_counter()
    trials = 0
    best = None
    generated = 0

    while trials == 0 or perf_counter() - started < budget_s:
        try:
            r = classic_run(
                sequence,
                seed=seed*100003 + trials,
                beam_width=width,
                restarts=1
            )
        except RuntimeError:
            trials += 1
            continue

        trials += 1
        generated += r.generated_partial_states

        if best is None or r.energy < best.energy:
            best = r

        if best.energy == -contact_upper_bound(sequence):
            break

    if best is None:
        raise RuntimeError('All classic Beam attempts exhausted')

    if not is_valid(best.protein):
        raise AssertionError('Invalid Beam fold')

    return best.energy, perf_counter()-started, generated, 0


def benchmark(repeats=5, seconds=1.0, width=300, include_unseen=True):
    if repeats < 1 or seconds <= 0 or width < 1:
        raise ValueError('repeats, seconds and width must be positive')

    rows = []
    cases = make_cases(include_unseen)

    for case_name, sequence in cases:
        for seed in range(repeats):
            methods = (
                ('Beam', 'Beam+B&B')
                if seed % 2 == 0
                else ('Beam+B&B', 'Beam')
            )

            for method in methods:
                if method == 'Beam':
                    en, elapsed, states, bound_pruned = classic_with_budget(
                        sequence, seed, seconds, width
                    )
                else:
                    r = bounded_run(
                        sequence,
                        seed=seed,
                        beam_width=width,
                        restarts=1000,
                        time_budget_s=seconds
                    )

                    if not is_valid(r.protein):
                        raise AssertionError('Invalid bounded fold')

                    en = r.energy
                    elapsed = r.seconds
                    states = r.generated
                    bound_pruned = r.bound_pruned

                rows.append({
                    'case': case_name,
                    'length': len(sequence),
                    'sequence': sequence,
                    'seed': seed,
                    'algorithm': method,
                    'nominal_budget_s': seconds,
                    'measured_s': round(elapsed, 6),
                    'energy': en,
                    'contacts': -en,
                    'contact_upper_bound': contact_upper_bound(sequence),
                    'gap_to_bound': contact_upper_bound(sequence) + en,
                    'generated_partial_states': states,
                    'bound_pruned_states': bound_pruned,
                })

        for method in ('Beam', 'Beam+B&B'):
            records = [
                r for r in rows
                if r['case'] == case_name and r['algorithm'] == method
            ]

            print(
                f'{case_name:<17} {method:<9} '
                f'best={min(r["energy"] for r in records):3d} '
                f'mean={mean(r["energy"] for r in records):6.2f} '
                f'time={mean(r["measured_s"] for r in records):.3f}s',
                flush=True
            )

    outdir = Path('results/optimized')
    outdir.mkdir(parents=True, exist_ok=True)

    with (outdir/'beam_bound_detailed.csv').open(
        'w', newline='', encoding='utf-8'
    ) as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    summary = []
    wins = ties = losses = 0

    for case_name, sequence in cases:
        means = {}

        for method in ('Beam', 'Beam+B&B'):
            subset = [
                r for r in rows
                if r['case'] == case_name and r['algorithm'] == method
            ]

            avg = mean(r['energy'] for r in subset)
            means[method] = avg

            summary.append({
                'case': case_name,
                'length': len(sequence),
                'algorithm': method,
                'runs': len(subset),
                'best_energy': min(r['energy'] for r in subset),
                'mean_energy': round(avg, 4),
                'mean_measured_s': round(
                    mean(r['measured_s'] for r in subset), 4
                ),
                'bound_hits': sum(
                    r['gap_to_bound'] == 0 for r in subset
                ),
                'mean_bound_pruned': round(
                    mean(r['bound_pruned_states'] for r in subset), 1
                ),
            })

        if means['Beam+B&B'] < means['Beam']:
            wins += 1
        elif means['Beam+B&B'] > means['Beam']:
            losses += 1
        else:
            ties += 1

    with (outdir/'beam_bound_summary.csv').open(
        'w', newline='', encoding='utf-8'
    ) as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)

    print(
        f'\nBeam+B&B vs Beam: '
        f'{wins} wins / {ties} ties / {losses} losses'
    )
    print(
        'Saved: results/optimized/beam_bound_detailed.csv, '
        'beam_bound_summary.csv'
    )

    return rows, summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()

    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--seconds', type=float, default=1.0)
    ap.add_argument('--width', type=int, default=300)
    ap.add_argument('--project-only', action='store_true')

    args = ap.parse_args()

    benchmark(
        args.repeats,
        args.seconds,
        args.width,
        not args.project_only
    )
