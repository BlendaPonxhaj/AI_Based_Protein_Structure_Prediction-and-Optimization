
"""Compare original B&B with Multi-Strategy B&B."""

import argparse
import csv
import random

from pathlib import Path
from statistics import mean

from src.algorithms.beam_branch_bound import (
    run as baseline
)
from src.algorithms.beam_multistrategy import (
    run as multi
)
from src.algorithms.beam_search import (
    contact_upper_bound
)
from src.energy import energy
from src.validation import is_valid


def make_cases(
    per_length=2,
    seed=2099,
    lengths=(20, 30, 40, 50, 60, 80)
):
    if per_length < 1:
        raise ValueError('per_length must be >= 1')

    rng = random.Random(seed)

    return [
        (
            f'n{n}_{j + 1}',
            ''.join(
                'H' if rng.random() < (
                    0.3, 0.5, 0.7
                )[j % 3] else 'P'
                for _ in range(n)
            )
        )
        for n in lengths
        for j in range(per_length)
    ]


def save_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        'w',
        newline='',
        encoding='utf-8'
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def benchmark(
    repeats=2,
    seconds=0.4,
    per_length=2,
    tag='quick',
    cohort_seed=2099,
    width=300,
    stagnation=2
):
    if repeats < 1 or seconds <= 0 or width < 1:
        raise ValueError('Invalid parameters')

    cases = make_cases(
        per_length,
        cohort_seed
    )

    outdir = (
        Path('results/optimized')
        / f'multistrategy_{tag}'
    )

    rows = []
    summary = []

    for idx, (case, seq) in enumerate(cases):

        for trial in range(repeats):

            run_seed = 42000 + idx * 101 + trial

            methods = [
                ('B&B', baseline),
                ('Multi', multi)
            ]

            # Alternate execution order.
            if (idx + trial) % 2:
                methods.reverse()

            for name, func in methods:

                common = dict(
                    sequence=seq,
                    seed=run_seed,
                    beam_width=width,
                    restarts=1000,
                    time_budget_s=seconds,
                    warm_start=True
                )

                if name == 'Multi':
                    result = func(
                        **common,
                        stagnation_trigger=stagnation
                    )
                else:
                    result = func(**common)

                if (
                    not is_valid(result.protein)
                    or energy(result.protein)
                    != result.energy
                ):
                    raise AssertionError(
                        f'Invalid fold: {case} / {name}'
                    )

                bound = contact_upper_bound(seq)

                rows.append({
                    'case': case,
                    'length': len(seq),
                    'sequence': seq,
                    'trial': trial,
                    'seed': run_seed,
                    'algorithm': name,
                    'contacts': -result.energy,
                    'energy': result.energy,
                    'bound': bound,
                    'gap': bound + result.energy,
                    'ratio_pct': (
                        round(
                            100 * -result.energy / bound,
                            3
                        ) if bound else 100.0
                    ),
                    'bound_hit': int(
                        -result.energy == bound
                    ),
                    'seconds': round(
                        result.seconds, 5
                    ),
                    'overrun': int(
                        result.seconds > seconds * 1.05
                    ),
                    'bound_pruned': result.bound_pruned,
                    'policy_attempts': (
                        str(dict(result.strategy_attempts))
                        if name == 'Multi'
                        else ''
                    )
                })

        a = [
            r for r in rows
            if r['case'] == case
            and r['algorithm'] == 'B&B'
        ]

        b = [
            r for r in rows
            if r['case'] == case
            and r['algorithm'] == 'Multi'
        ]

        mean_a = mean(
            r['contacts'] for r in a
        )

        mean_b = mean(
            r['contacts'] for r in b
        )

        summary.append({
            'case': case,
            'length': len(seq),
            'baseline_contacts': mean_a,
            'multi_contacts': mean_b,
            'gain': round(mean_b - mean_a, 4),
            'baseline_seconds': round(
                mean(r['seconds'] for r in a), 4
            ),
            'multi_seconds': round(
                mean(r['seconds'] for r in b), 4
            )
        })

        print(
            f'{case:7} '
            f'B&B={mean_a:6.2f}  '
            f'Multi={mean_b:6.2f}  '
            f'gain={mean_b - mean_a:+.2f}',
            flush=True
        )

        save_csv(
            outdir / 'detailed.csv',
            rows
        )

        save_csv(
            outdir / 'by_case.csv',
            summary
        )

    wins = sum(
        r['gain'] > 0 for r in summary
    )

    ties = sum(
        r['gain'] == 0 for r in summary
    )

    losses = sum(
        r['gain'] < 0 for r in summary
    )

    print(
        f'\nMulti vs B&B: '
        f'{wins} wins / '
        f'{ties} ties / '
        f'{losses} losses'
    )

    print(
        'Mean gain in H-H contacts per run:',
        round(
            mean(r['gain'] for r in summary),
            4
        )
    )

    print(
        'Measured overruns (B&B / Multi):',
        sum(
            r['overrun'] for r in rows
            if r['algorithm'] == 'B&B'
        ),
        '/',
        sum(
            r['overrun'] for r in rows
            if r['algorithm'] == 'Multi'
        )
    )

    print(
        'CSV:',
        outdir / 'detailed.csv'
    )

    print(
        'Upper bound may be loose; '
        'equal nominal budgets do not imply '
        'exact equal runtime.'
    )

    return rows, summary


if __name__ == '__main__':

    ap = argparse.ArgumentParser()

    ap.add_argument(
        '--repeats',
        type=int,
        default=2
    )
    ap.add_argument(
        '--seconds',
        type=float,
        default=0.4
    )
    ap.add_argument(
        '--per-length',
        type=int,
        default=2
    )
    ap.add_argument(
        '--tag',
        default='quick'
    )
    ap.add_argument(
        '--cohort-seed',
        type=int,
        default=2099
    )
    ap.add_argument(
        '--width',
        type=int,
        default=300
    )
    ap.add_argument(
        '--stagnation',
        type=int,
        default=2
    )

    args = ap.parse_args()

    benchmark(
        args.repeats,
        args.seconds,
        args.per_length,
        args.tag,
        args.cohort_seed,
        args.width,
        args.stagnation
    )
