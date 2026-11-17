
"""Compare Beam, SA, and Beam+SA using matched nominal wall-clock budgets.

Benchmarks report measured wall time because an individual Beam/SA run cannot
be stopped exactly at its budget. Beam's partial expansions and SA's energy
calls are different work units and should not be conflated.
"""
import argparse
import csv
import random
from pathlib import Path
from statistics import mean
from time import perf_counter

from data.sequences import SEQUENCES
from src.algorithms.beam_search import contact_upper_bound, run as beam_run
from src.algorithms.beam_sa_hybrid import run as hybrid_run
from src.algorithms.simulated_annealing import run as sa_run
from src.validation import is_valid


def cases(include_unseen=True):
    result = [(f"project_n{len(s)}", s) for s in SEQUENCES]
    if include_unseen:
        rng = random.Random(2026)
        for length in (20, 30, 40, 50, 60):
            for j in range(2):
                seq = ''.join(rng.choices('HP', k=length))
                result.append((f"unseen_n{length}_{j + 1}", seq))
    return result


def beam_timed(sequence, seed, seconds, width):
    start = perf_counter()
    best = None
    rounds = 0
    generated = 0
    bound = contact_upper_bound(sequence)
    while rounds == 0 or perf_counter() - start < seconds:
        try:
            out = beam_run(sequence, seed=seed * 100003 + rounds,
                           beam_width=width, restarts=1)
        except RuntimeError:
            rounds += 1
            continue
        generated += out.generated_partial_states
        rounds += 1
        if best is None or out.energy < best.energy:
            best = out
        if best.energy == -bound:
            break
    if best is None:
        raise RuntimeError("All classical Beam runs exhausted")
    assert is_valid(best.protein)
    return best.energy, perf_counter() - start, rounds, generated


def sa_timed(sequence, seed, seconds, steps):
    start = perf_counter()
    best_energy = 0
    rounds = 0
    evaluations = 0
    bound = contact_upper_bound(sequence)
    while rounds == 0 or perf_counter() - start < seconds:
        protein, _, n = sa_run(sequence, seed=seed * 100003 + rounds, steps=steps)
        assert is_valid(protein)
        from src.energy import energy
        best_energy = min(best_energy, energy(protein))
        evaluations += n
        rounds += 1
        if best_energy == -bound:
            break
    return best_energy, perf_counter() - start, rounds, evaluations


def benchmark(repeats=3, seconds=0.7, width=300, sa_steps=500, include_unseen=True):
    if repeats < 1 or seconds <= 0:
        raise ValueError("repeats and seconds must be positive")
    rows = []
    input_cases = cases(include_unseen)
    for case, sequence in input_cases:
        for seed in range(repeats):
            # Rotate evaluation order to reduce any systematic warm-up advantage.
            order = ('Beam', 'Beam+SA', 'SA')
            order = order[seed % 3:] + order[:seed % 3]
            for algorithm in order:
                if algorithm == 'Beam':
                    e, elapsed, rounds, units = beam_timed(sequence, seed, seconds, width)
                    work_unit = 'partial_states'
                elif algorithm == 'SA':
                    e, elapsed, rounds, units = sa_timed(sequence, seed, seconds, sa_steps)
                    work_unit = 'full_energy_evaluations'
                else:
                    out = hybrid_run(sequence, seed=seed, beam_width=width,
                                     sa_steps=sa_steps, time_budget_s=seconds)
                    e, elapsed, rounds = out.energy, out.seconds, out.beam_runs
                    units = out.beam_partial_generated
                    work_unit = 'partial_states_plus_SA_evaluations'
                rows.append({
                    'case': case, 'length': len(sequence), 'sequence': sequence,
                    'seed': seed, 'algorithm': algorithm,
                    'nominal_budget_s': seconds, 'measured_s': round(elapsed, 6),
                    'energy': e, 'contacts': -e,
                    'contact_upper_bound': contact_upper_bound(sequence),
                    'gap_to_upper_bound': contact_upper_bound(sequence) + e,
                    'restarts': rounds, 'work_units': units, 'work_unit_type': work_unit,
                    'sa_energy_evaluations': out.sa_energy_evaluations if algorithm == 'Beam+SA' else (units if algorithm == 'SA' else 0),
                })
        for algorithm in ('Beam', 'Beam+SA', 'SA'):
            sample = [r for r in rows if r['case'] == case and r['algorithm'] == algorithm]
            print(f"{case:<15} {algorithm:<7} best={min(r['energy'] for r in sample):>3} "
                  f"mean={mean(r['energy'] for r in sample):>6.2f} "
                  f"time={mean(r['measured_s'] for r in sample):.3f}s", flush=True)

    output = Path('results/optimized')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'beam_sa_detailed.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    wins = ties = losses = 0
    for case, sequence in input_cases:
        by_alg = {}
        for algorithm in ('Beam', 'Beam+SA', 'SA'):
            sample = [r for r in rows if r['case'] == case and r['algorithm'] == algorithm]
            avg = mean(r['energy'] for r in sample)
            by_alg[algorithm] = avg
            summary.append({
                'case': case, 'length': len(sequence), 'algorithm': algorithm,
                'runs': len(sample), 'best_energy': min(r['energy'] for r in sample),
                'mean_energy': round(avg, 4),
                'mean_measured_s': round(mean(r['measured_s'] for r in sample), 4),
                'upper_bound_contacts': contact_upper_bound(sequence),
                'upper_bound_hits': sum(r['gap_to_upper_bound'] == 0 for r in sample),
            })
        if by_alg['Beam+SA'] < by_alg['Beam']:
            wins += 1
        elif by_alg['Beam+SA'] > by_alg['Beam']:
            losses += 1
        else:
            ties += 1
    with (output / 'beam_sa_summary.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nBeam+SA vs Beam: {wins} wins, {ties} ties, {losses} losses (by mean energy)")
    print("Saved: results/optimized/beam_sa_detailed.csv, beam_sa_summary.csv")
    return rows, summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--seconds', type=float, default=0.7)
    ap.add_argument('--width', type=int, default=300)
    ap.add_argument('--sa-steps', type=int, default=500)
    ap.add_argument('--project-only', action='store_true')
    args = ap.parse_args()
    benchmark(args.repeats, args.seconds, args.width, args.sa_steps,
              include_unseen=not args.project_only)
