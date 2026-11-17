
"""Compare Beam+B&B against experimental free-space guidance."""

import argparse
import csv
import random

from pathlib import Path
from statistics import mean

from src.algorithms.beam_branch_bound import run as original
from src.algorithms.beam_bound_space import run as guided
from src.algorithms.beam_search import contact_upper_bound

from src.energy import energy
from src.validation import is_valid


def benchmark(
    repeats=3,
    seconds=0.7,
    width=300,
    samples_per_length=2,
    seed=2057,
    output='results/optimized/space_guided'
):
    if (
        repeats < 1 or seconds <= 0
        or width < 1 or samples_per_length < 1
    ):
        raise ValueError('Invalid benchmark parameters')

    rng = random.Random(seed)
    cases = []

    for n in (30, 40, 50, 60, 80):
        for k in range(samples_per_length):
            ph = (0.3, 0.5, 0.7)[k % 3]

            seq = ''.join(
                'H' if rng.random() < ph else 'P'
                for _ in range(n)
            )

            cases.append((f'n{n}_{k+1}', seq))

    rows = []

    for name, seq in cases:
        for repetition in range(repeats):

            algs = [
                ('B&B', original),
                ('B&B+Space', guided)
            ]

            if repetition % 2:
                algs.reverse()

            for label, runner in algs:

                r = runner(
                    seq,
                    seed=71 + repetition,
                    beam_width=width,
                    restarts=1000,
                    time_budget_s=seconds,
                    warm_start=True,
                    bound_weight=0.07
                )

                if (
                    not is_valid(r.protein)
                    or energy(r.protein) != r.energy
                ):
                    raise AssertionError(
                        f'Invalid fold from {label}'
                    )

                bound = contact_upper_bound(seq)

                rows.append({
                    'case': name,
                    'length': len(seq),
                    'sequence': seq,
                    'seed': 71 + repetition,
                    'algorithm': label,
                    'energy': r.energy,
                    'contacts': -r.energy,
                    'upper_bound': bound,
                    'gap': bound + r.energy,
                    'measured_seconds': round(r.seconds, 5),
                    'overrun': int(r.seconds > seconds * 1.05),
                    'bound_pruned': r.bound_pruned
                })

        a = [
            r for r in rows
            if r['case'] == name and r['algorithm'] == 'B&B'
        ]

        b = [
            r for r in rows
            if r['case'] == name and r['algorithm'] == 'B&B+Space'
        ]

        print(
            f'{name:8} '
            f'B&B={mean(r["energy"] for r in a):6.2f}  '
            f'B&B+Space={mean(r["energy"] for r in b):6.2f}  '
            f'time={mean(r["measured_seconds"] for r in b):.3f}s',
            flush=True
        )

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)

    with (out / 'space_comparison.csv').open(
        'w', newline='', encoding='utf-8'
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    wins = ties = losses = 0

    for name, _ in cases:

        base = mean(
            r['energy'] for r in rows
            if r['case'] == name
            and r['algorithm'] == 'B&B'
        )

        new = mean(
            r['energy'] for r in rows
            if r['case'] == name
            and r['algorithm'] == 'B&B+Space'
        )

        if new < base:
            wins += 1
        elif new > base:
            losses += 1
        else:
            ties += 1

    print(
        f'B&B+Space: {wins} wins / '
        f'{ties} ties / {losses} losses'
    )

    print('Saved:', out / 'space_comparison.csv')

    return rows, (wins, ties, losses)


if __name__ == '__main__':
    p = argparse.ArgumentParser()

    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--seconds', type=float, default=0.7)
    p.add_argument('--width', type=int, default=300)
    p.add_argument('--samples-per-length', type=int, default=2)

    args = p.parse_args()

    benchmark(
        args.repeats,
        args.seconds,
        args.width,
        args.samples_per_length
    )
