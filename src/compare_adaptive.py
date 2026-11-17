
"""Time-budgeted comparison: original Beam vs Adaptive Beam + Local Search.

Both methods get the SAME nominal wall-clock budget for each sequence/seed.
An individual original-beam restart can slightly overrun its allotted time;
this is reported as measured_seconds, so the comparison stays transparent.
The old GA/SA numbers in results/tables are not mixed with these timings.
"""

import argparse
import csv
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

from data.sequences import SEQUENCES
from src.algorithms.beam_search import run as beam_run, contact_upper_bound
from src.algorithms.adaptive_beam import run as adaptive_run
from src.validation import is_valid


def make_sequences(seed: int = 2026) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    cases = [(f'project_n{len(s)}', s) for s in SEQUENCES]
    for n in (20, 30, 40):
        for index in range(3):
            # Fixed and unseen synthetic inputs, generated without looking at results.
            s = ''.join(rng.choices('HP', k=n))
            cases.append((f'unseen_n{n}_{index+1}', s))
    return cases


def original_with_time_budget(sequence: str, seed: int, seconds: float, width: int):
    deadline = perf_counter() + seconds
    start = perf_counter()
    best = None
    trials = 0
    partial_generated = 0
    overlap_rejections = 0
    beam_pruned = 0
    bound = contact_upper_bound(sequence)
    while perf_counter() < deadline or trials == 0:
        result = beam_run(sequence, seed=seed * 100003 + trials, beam_width=width, restarts=1)
        trials += 1
        partial_generated += result.generated_partial_states
        overlap_rejections += result.invalid_overlap_candidates
        beam_pruned += result.removed_by_beam
        if best is None or result.energy < best.energy:
            best = result
        if best.energy == -bound:
            break
    assert best is not None and is_valid(best.protein)
    return {
        'energy': best.energy,
        'seconds': perf_counter() - start,
        'restarts': trials,
        'partial_states': partial_generated,
        'overlaps': overlap_rejections,
        'pruned': beam_pruned,
        'local_energy_evaluations': 0,
    }


def benchmark(repeats: int = 3, seconds: float = 0.7, width: int = 300,
              max_width: int = 600, baseline_width: int = 300, include_unseen: bool = True):
    if repeats < 1 or seconds <= 0:
        raise ValueError('repeats must be positive and seconds > 0')
    path = Path('results/optimized')
    path.mkdir(parents=True, exist_ok=True)
    cases = make_sequences() if include_unseen else [(f'project_n{len(s)}', s) for s in SEQUENCES]
    rows = []

    for case, seq in cases:
        for trial in range(repeats):
            # Alternate execution order to limit the effect of CPU warming.
            names = ('Beam', 'Adaptive+LS') if trial % 2 == 0 else ('Adaptive+LS', 'Beam')
            results = {}
            for name in names:
                if name == 'Beam':
                    results[name] = original_with_time_budget(seq, trial, seconds, baseline_width)
                else:
                    result = adaptive_run(
                        seq, seed=trial, beam_width=width, max_width=max_width,
                        restarts=1000, local_steps=80, time_budget_s=seconds,
                    )
                    if not is_valid(result.protein):
                        raise AssertionError('Invalid adaptive protein')
                    results[name] = {
                        'energy': result.energy,
                        'seconds': result.seconds,
                        'restarts': result.restarts_completed,
                        'partial_states': result.generated_partial_states,
                        'overlaps': result.invalid_overlap_candidates,
                        'pruned': result.beam_pruned_states,
                        'local_energy_evaluations': result.local_energy_evaluations,
                    }
            for name in ('Beam', 'Adaptive+LS'):
                r = results[name]
                rows.append({
                    'case': case, 'length': len(seq), 'sequence': seq,
                    'seed': trial, 'algorithm': name, 'budget_seconds': seconds,
                    'upper_bound_contacts': contact_upper_bound(seq),
                    'energy': r['energy'], 'contacts': -r['energy'],
                    'gap_to_bound': contact_upper_bound(seq) + r['energy'],
                    'measured_seconds': round(r['seconds'], 6),
                    'completed_restarts': r['restarts'],
                    'generated_partial_states': r['partial_states'],
                    'invalid_overlap_candidates': r['overlaps'],
                    'beam_pruned_states': r['pruned'],
                    'local_energy_evaluations': r['local_energy_evaluations'],
                })
        for name in ('Beam', 'Adaptive+LS'):
            subset = [r for r in rows if r['case'] == case and r['algorithm'] == name]
            print(f'{case:16s} {name:11s} best={min(r["energy"] for r in subset):3d} '
                  f'mean={mean(r["energy"] for r in subset):6.2f} '
                  f'time={mean(r["measured_seconds"] for r in subset):.3f}s', flush=True)

    detailed = path / 'adaptive_fair_detailed.csv'
    with detailed.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for case, seq in cases:
        for name in ('Beam', 'Adaptive+LS'):
            subset = [r for r in rows if r['case'] == case and r['algorithm'] == name]
            summary.append({
                'case': case, 'length': len(seq), 'algorithm': name, 'runs': len(subset),
                'best_energy': min(r['energy'] for r in subset),
                'mean_energy': round(mean(r['energy'] for r in subset), 4),
                'mean_seconds': round(mean(r['measured_seconds'] for r in subset), 4),
                'mean_partial_states': round(mean(r['generated_partial_states'] for r in subset), 1),
                'upper_bound_contacts': contact_upper_bound(seq),
                'bound_hits': sum(r['gap_to_bound'] == 0 for r in subset),
            })
    with (path / 'adaptive_fair_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    wins = ties = losses = 0
    for case, _ in cases:
        b = next(r for r in summary if r['case'] == case and r['algorithm'] == 'Beam')
        a = next(r for r in summary if r['case'] == case and r['algorithm'] == 'Adaptive+LS')
        if a['mean_energy'] < b['mean_energy']:
            wins += 1
        elif a['mean_energy'] > b['mean_energy']:
            losses += 1
        else:
            ties += 1
    print(f'\nAdaptive+LS vs Beam mean-energy cases: {wins} wins / {ties} ties / {losses} losses')
    print(f'CSV written to {detailed} and adaptive_fair_summary.csv')
    return rows, summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--seconds', type=float, default=0.7)
    ap.add_argument('--width', type=int, default=300)
    ap.add_argument('--max-width', type=int, default=600)
    ap.add_argument('--baseline-width', type=int, default=300)
    ap.add_argument('--project-only', action='store_true')
    options = ap.parse_args()
    benchmark(options.repeats, options.seconds, options.width, options.max_width,
              options.baseline_width, not options.project_only)
