
"""Tune Beam + Branch-and-Bound without modifying the existing algorithms.

Run from the repository root:
    python -m src.tune_beam_bound --repeats 3 --seconds 0.7

The development set selects ONE candidate; a different, fixed holdout set
assesses it against the unchanged baseline. A holdout advantage is not proof
of superiority; repeat with more unseen sequences and independent seeds.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import random
from statistics import mean

from src.algorithms.beam_branch_bound import run as bounded_run
from src.algorithms.beam_search import contact_upper_bound
from src.energy import energy
from src.validation import is_valid


@dataclass(frozen=True)
class Config:
    name: str
    beam_width: int
    restarts: int
    bound_weight: float
    warm_start: bool = True


BASELINE = Config('baseline_w300', 300, 1000, 0.07, True)
CONFIGS = (
    BASELINE,
    Config('w150', 150, 1000, 0.07),
    Config('w220', 220, 1000, 0.07),
    Config('w450', 450, 1000, 0.07),
    Config('w300_r4', 300, 4, 0.07),
    Config('w300_bw012', 300, 1000, 0.12),
    Config('w300_no_warm', 300, 1000, 0.07, False),
)


def generate_cases(seed: int, per_length: int, lengths: tuple[int, ...]):
    """Create independent synthetic HP sequences. Never tune on the holdout."""
    rng = random.Random(seed)
    cases = []
    for n in lengths:
        for j in range(per_length):
            # Mix H-rich, balanced and P-rich sequences (not only 50/50).
            hydrophobic_fraction = (0.3, 0.5, 0.7)[(n // 10 + j) % 3]
            seq = ''.join('H' if rng.random() < hydrophobic_fraction else 'P'
                          for _ in range(n))
            cases.append((f'n{n}_{j + 1}', seq))
    return cases


def evaluate(config, cases, repeats, seconds, split):
    rows = []
    for case_id, seq in cases:
        bound = contact_upper_bound(seq)
        for seed in range(repeats):
            result = bounded_run(
                sequence=seq, seed=seed + 717,
                beam_width=config.beam_width, restarts=config.restarts,
                time_budget_s=seconds, bound_weight=config.bound_weight,
                warm_start=config.warm_start,
            )
            if not is_valid(result.protein) or energy(result.protein) != result.energy:
                raise AssertionError(f'Invalid structure or energy: {config.name}/{case_id}')
            contacts = -result.energy
            if contacts > bound:
                raise AssertionError(f'Found more contacts than the upper bound: {case_id}')
            ratio = contacts / bound if bound else 1.0
            rows.append({
                'split': split, 'case': case_id, 'length': len(seq),
                'sequence': seq, 'h_fraction': round(seq.count('H') / len(seq), 4),
                'seed': seed + 717, 'config': config.name,
                'beam_width': config.beam_width, 'restarts_limit': config.restarts,
                'bound_weight': config.bound_weight, 'warm_start': config.warm_start,
                'budget_s': seconds, 'seconds_measured': round(result.seconds, 5),
                'energy': result.energy, 'contacts': contacts,
                'upper_bound_contacts': bound, 'gap_to_bound': bound - contacts,
                'percent_of_upper_bound': round(100 * ratio, 4),
                'bound_hit': int(contacts == bound),
                'generated_partial_states': result.generated,
                'bound_pruned': result.bound_pruned,
                'beam_pruned': result.beam_pruned,
                'overlap_rejections': result.invalid_overlaps,
                'completed_restarts': result.completed_restarts,
                'overran_budget': int(result.seconds > seconds * 1.05),
            })
    return rows


def summarize(rows):
    """Aggregate per-sequence, then average: lengths get equal case weighting."""
    config = rows[0]['config']
    grouped = {}
    for r in rows:
        grouped.setdefault(r['case'], []).append(r)
    per_case = []
    for case_name, group in grouped.items():
        per_case.append({
            'case': case_name,
            'mean_percent': mean(r['percent_of_upper_bound'] for r in group),
            'mean_contacts': mean(r['contacts'] for r in group),
            'mean_gap': mean(r['gap_to_bound'] for r in group),
        })
    return {
        'config': config,
        'cases': len(per_case),
        'runs': len(rows),
        'mean_percent': round(mean(r['mean_percent'] for r in per_case), 4),
        'mean_gap': round(mean(r['mean_gap'] for r in per_case), 4),
        'mean_seconds': round(mean(r['seconds_measured'] for r in rows), 4),
        'bound_hits': sum(r['bound_hit'] for r in rows),
        'overruns': sum(r['overran_budget'] for r in rows),
        'mean_bound_pruned': round(mean(r['bound_pruned'] for r in rows), 1),
    }


def _save_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _show(summary):
    print(
        f"{summary['config']:<18} bound={summary['mean_percent']:6.2f}% "
        f"gap={summary['mean_gap']:5.2f} "
        f"hits={summary['bound_hits']:>2}/{summary['runs']:<2} "
        f"time={summary['mean_seconds']:.3f}s "
        f"overruns={summary['overruns']}",
        flush=True,
    )


def benchmark(repeats=3, seconds=0.7, per_length=1, lengths=(40, 50, 60, 80),
              output='results/optimized/beam_tuning'):
    if repeats < 1 or seconds <= 0 or per_length < 1:
        raise ValueError('repeats, seconds and per_length must be positive')
    if not lengths or any(n < 3 for n in lengths):
        raise ValueError('lengths must all be >= 3')

    development = generate_cases(2027, per_length, lengths)
    holdout = generate_cases(2031, per_length, lengths)
    if {seq for _, seq in development} & {seq for _, seq in holdout}:
        raise AssertionError('Development and holdout sequences overlap')

    outdir = Path(output)
    print(f'DEVELOPMENT SET: {len(development)} new HP sequences; {repeats} repetitions each')
    detailed = []
    scores = []
    for cfg in CONFIGS:
        rows = evaluate(cfg, development, repeats, seconds, 'development')
        detailed.extend(rows)
        metric = summarize(rows)
        scores.append(metric)
        _show(metric)
    _save_csv(outdir / 'development_detailed.csv', detailed)
    _save_csv(outdir / 'development_summary.csv', scores)

    # Select using only the development split. Tie breaks favor faster results,
    # and then the unmodified baseline to avoid needless complexity.
    baseline_score = next(s for s in scores if s['config'] == BASELINE.name)
    # Reject candidates with a substantially higher deadline-overrun fraction.
    # Tiny apparent improvements can be random; require +0.5 percentage points.
    max_overruns = max(
        baseline_score['overruns'] / baseline_score['runs'] + 0.05, 0.10
    )
    eligible = [s for s in scores if s['overruns'] / s['runs'] <= max_overruns]
    winner = max(eligible, key=lambda s: (s['mean_percent'], -s['mean_seconds']))
    if winner['mean_percent'] < baseline_score['mean_percent'] + 0.5:
        winner = baseline_score
    config_by_name = {cfg.name: cfg for cfg in CONFIGS}
    selected = config_by_name[winner['config']]
    print(f'\nSELECTED ON DEVELOPMENT ONLY: {selected.name}')
    print(f'Required improvement to replace baseline: +0.5 percentage points,')
    print('without a substantially worse time-budget overrun rate.')

    print(f'\nHOLDOUT SET: {len(holdout)} entirely different HP sequences')
    holdout_detail = []
    for cfg in (BASELINE, selected) if selected != BASELINE else (BASELINE,):
        rows = evaluate(cfg, holdout, repeats, seconds, 'holdout')
        holdout_detail.extend(rows)
        _show(summarize(rows))
    _save_csv(outdir / 'holdout_detailed.csv', holdout_detail)
    holdout_summary = [
        summarize([r for r in holdout_detail if r['config'] == cfg.name])
        for cfg in ((BASELINE, selected) if selected != BASELINE else (BASELINE,))
    ]
    _save_csv(outdir / 'holdout_summary.csv', holdout_summary)

    print('\nNOTE: Upper-bound percentages are relative to a PROVEN but often LOOSE bound;')
    print('they do not imply the same percentage of an unknown exact optimum.')
    print('NOTE: Measured times may exceed the nominal budget because Beam warm-start')
    print('cannot be interrupted mid-run. Check the overruns column.')
    print(f'Saved CSV files in: {outdir}')
    return scores, holdout_summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Tune Beam + B&B with independent holdout')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--seconds', type=float, default=0.7)
    ap.add_argument('--per-length', type=int, default=1)
    ap.add_argument('--lengths', type=int, nargs='+', default=(40, 50, 60, 80))
    ap.add_argument('--output', default='results/optimized/beam_tuning')
    args = ap.parse_args()
    benchmark(args.repeats, args.seconds, args.per_length, tuple(args.lengths), args.output)
