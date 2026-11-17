
"""Independent final benchmark for the 2D HP project.

Methods: GA, SA, Beam, Beam+B&B. Original operators/energy reused.
GA/SA have deadline-aware loops because the repository's original run()
functions take fixed generation/step counts. This adaptation changes the
stopping rule, NOT their search/mutation/acceptance rules.

Beam restarts and B&B warm starts cannot be interrupted mid-run, so their
wall-clock budgets are SOFT. Always inspect the measured time/overruns.

Run from repository root:
  python -m src.final_benchmark --cases-per-length 1 --repeats 2 --seconds .3 --tag quick
  python -m src.final_benchmark --cases-per-length 6 --repeats 20 --seconds 2 --tag final
  python -m src.final_benchmark --memory-only --tag memory
"""
from __future__ import annotations
import argparse
import csv
import math
import random
import statistics
import time
import tracemalloc
from pathlib import Path

from src.algorithms.beam_search import contact_upper_bound, run as beam_run
from src.algorithms.beam_branch_bound import run as bounded_run
from src.energy import energy
from src.moves import random_protein, crossover, pivot
from src.protein import Protein
from src.validation import is_valid

METHODS = ("GA", "SA", "Beam", "Beam+B&B")
LENGTHS = (20, 30, 40, 50, 60, 80)


def make_cases(per_length=6, seed=2051, lengths=LENGTHS):
    """Fixed unseen test cohort, including H-poor/balanced/H-rich cases."""
    if per_length < 1 or any(n < 3 for n in lengths):
        raise ValueError("Invalid cohort size or protein lengths")
    rng = random.Random(seed)
    cases = []
    for n in lengths:
        for j in range(per_length):
            p_h = (0.30, 0.50, 0.70)[j % 3]
            seq = "".join("H" if rng.random() < p_h else "P" for _ in range(n))
            cases.append((f"n{n}_{j+1}", seq, p_h))
    return cases


def _straight(sequence):
    return Protein(sequence, tuple((i, 0) for i in range(len(sequence))))


def _ga_timed(sequence, seed, seconds):
    """Same elitism, tournament, crossover, pivot as GA.run; time stopping."""
    started = time.perf_counter()
    deadline = started + seconds
    rng = random.Random(seed)
    population_size = 30
    bound = contact_upper_bound(sequence)
    scored = []
    best, best_e = _straight(sequence), 0
    evaluations = generations = 0

    # Charge initialization to budget too.
    for _ in range(population_size):
        if time.perf_counter() >= deadline:
            break
        p = random_protein(sequence, rng)
        e = energy(p)
        evaluations += 1
        scored.append((e, p))
        if e < best_e:
            best_e, best = e, p
    if not scored:
        return best, best_e, evaluations, generations, time.perf_counter()-started

    while time.perf_counter() < deadline and -best_e < bound:
        scored.sort(key=lambda item: item[0])
        new = [scored[0]]  # elitism
        while len(new) < population_size and time.perf_counter() < deadline:
            def tournament():
                return min(rng.sample(scored, min(3, len(scored))), key=lambda r: r[0])[1]
            child = crossover(tournament(), tournament(), rng)
            if rng.random() < .7:
                child = pivot(child, rng)
            e = energy(child)
            evaluations += 1
            new.append((e, child))
            if e < best_e:
                best_e, best = e, child
        if len(new) < population_size:
            break
        scored = new
        generations += 1
    return best, best_e, evaluations, generations, time.perf_counter()-started


def _sa_timed(sequence, seed, seconds):
    """Same pivot, Metropolis criterion, cooling as SA.run, with restarts."""
    started = time.perf_counter()
    deadline = started + seconds
    rng = random.Random(seed)
    bound = contact_upper_bound(sequence)
    best, best_e = _straight(sequence), 0
    evaluations = steps = 0
    while time.perf_counter() < deadline and -best_e < bound:
        current = random_protein(sequence, rng)
        current_e = energy(current)
        evaluations += 1
        if current_e < best_e:
            best, best_e = current, current_e
        # Cooling resets after the original 3,200-step SA schedule.
        for i in range(3200):
            if time.perf_counter() >= deadline or -best_e == bound:
                break
            candidate = pivot(current, rng)
            steps += 1
            if candidate.coords == current.coords:
                continue
            e = energy(candidate)
            evaluations += 1
            temp = max(1e-6, 3.0 * (0.998 ** i))
            if e <= current_e or rng.random() < math.exp((current_e-e)/temp):
                current, current_e = candidate, e
                if e < best_e:
                    best, best_e = candidate, e
    return best, best_e, evaluations, steps, time.perf_counter()-started


def _beam_timed(sequence, seed, seconds, width=300):
    started = time.perf_counter()
    bound = contact_upper_bound(sequence)
    best, best_e = _straight(sequence), 0
    partial = overlaps = pruned = valid_states = runs = 0
    while time.perf_counter()-started < seconds and -best_e < bound:
        try:
            r = beam_run(sequence, seed=seed*100003+runs,
                         beam_width=width, restarts=1)
        except RuntimeError:
            runs += 1
            continue
        runs += 1
        partial += r.generated_partial_states
        valid_states += r.valid_partial_states
        overlaps += r.invalid_overlap_candidates
        pruned += r.removed_by_beam
        if r.energy < best_e:
            best, best_e = r.protein, r.energy
    return best, best_e, partial, runs, time.perf_counter()-started, overlaps, pruned, valid_states


def evaluate(method, sequence, seed, seconds, width=300):
    if method == "GA":
        best, best_e, work, steps, elapsed = _ga_timed(sequence, seed, seconds)
        kind, overlaps, bound_pruned, beam_pruned, valid_states, symmetry_pruned, trapped_pruned = (
            "full_energy_evaluations", None, None, None, None, None, None)
    elif method == "SA":
        best, best_e, work, steps, elapsed = _sa_timed(sequence, seed, seconds)
        kind, overlaps, bound_pruned, beam_pruned, valid_states, symmetry_pruned, trapped_pruned = (
            "full_energy_evaluations", None, None, None, None, None, None)
    elif method == "Beam":
        best, best_e, work, steps, elapsed, overlaps, beam_pruned, valid_states = _beam_timed(sequence, seed, seconds, width)
        kind, bound_pruned, symmetry_pruned, trapped_pruned = "generated_partial_states", 0, 0, 0
    elif method == "Beam+B&B":
        r = bounded_run(sequence, seed=seed, beam_width=width, restarts=1000,
                        bound_weight=.07, warm_start=True, time_budget_s=seconds)
        best, best_e, work, steps, elapsed = (r.protein, r.energy, r.generated,
                                             r.completed_restarts, r.seconds)
        overlaps, bound_pruned, beam_pruned = r.invalid_overlaps, r.bound_pruned, r.beam_pruned
        valid_states, symmetry_pruned, trapped_pruned = r.valid, r.symmetry_pruned, r.trapped_pruned
        kind = "generated_partial_states"
    else:
        raise ValueError(f"Unknown algorithm: {method}")
    if not is_valid(best) or energy(best) != best_e:
        raise AssertionError(f"Invalid structure or energy from {method}")
    bound = contact_upper_bound(sequence)
    contacts = -best_e
    if not 0 <= contacts <= bound:
        raise AssertionError("Upper bound violated")
    return dict(algorithm=method, energy=best_e, contacts=contacts,
                upper_bound=bound, gap=bound-contacts,
                achieved_pct=round(100*contacts/bound, 4) if bound else 100.,
                bound_hit=int(contacts == bound),
                seconds=round(elapsed, 6),
                overrun=int(elapsed > seconds*1.05),
                work=work, work_type=kind, iterations_or_runs=steps,
                overlap_rejections=overlaps, valid_partial_states=valid_states,
                symmetry_pruned=symmetry_pruned, trapped_pruned=trapped_pruned,
                bound_pruned=bound_pruned, beam_pruned=beam_pruned,
                candidate_pruned_pct=(round(100 * (beam_pruned + bound_pruned + symmetry_pruned + trapped_pruned) / valid_states, 4)
                                      if valid_states else None))


def _csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, columns):
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in columns)
        grouped.setdefault(key, []).append(row)
    output = []
    for key, group in sorted(grouped.items()):
        energies = [r["energy"] for r in group]
        output.append({**dict(zip(columns, key)),
                       "runs": len(group),
                       "best_energy": min(energies),
                       "mean_energy": round(statistics.mean(energies), 4),
                       "std_energy": round(statistics.stdev(energies), 4) if len(group)>1 else 0.,
                       "mean_gap": round(statistics.mean(r["gap"] for r in group), 4),
                       "mean_achieved_pct": round(statistics.mean(r["achieved_pct"] for r in group), 4),
                       "bound_hits": sum(r["bound_hit"] for r in group),
                       "mean_seconds": round(statistics.mean(r["seconds"] for r in group), 5),
                       "overruns": sum(r["overrun"] for r in group),
                       "mean_candidate_pruned_pct": (round(statistics.mean(
                           r["candidate_pruned_pct"] for r in group), 4)
                           if all(r.get("candidate_pruned_pct") is not None for r in group) else "")})
    return output


def _chart(summary, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return
    for field, ylabel, filename in (
        ("mean_achieved_pct", "% of H-H upper bound", "upper_bound.png"),
        ("mean_gap", "Mean contacts below upper bound", "gap.png"),
        ("mean_seconds", "Measured execution time (seconds)", "time.png"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5))
        for method in METHODS:
            group = [r for r in summary if r["algorithm"] == method]
            ax.plot([r["length"] for r in group], [r[field] for r in group],
                    marker="o", label=method)
        ax.set(xlabel="Protein length", ylabel=ylabel, title=f"{ylabel} by length")
        ax.legend()
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(outdir/filename, dpi=160)
        plt.close(fig)


def benchmark(repeats=20, seconds=2., cases_per_length=6, tag="final", cohort_seed=2051,
              lengths=LENGTHS):
    if repeats < 1 or seconds <= 0 or cases_per_length < 1:
        raise ValueError("repeats/seconds/cases must be positive")
    cases = make_cases(cases_per_length, cohort_seed, lengths)
    outdir = Path("results/optimized") / f"benchmark_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    _csv(outdir/"sequences.csv", [dict(case=name, length=len(seq),
         h_fraction=round(seq.count("H")/len(seq), 4), sequence=seq,
         target_h_fraction=target) for name, seq, target in cases])
    rows = []
    for idx, (name, sequence, target) in enumerate(cases):
        for trial in range(repeats):
            seed = 10000 + 10000*idx + trial
            order = list(METHODS)
            random.Random(seed).shuffle(order)
            for method in order:
                result = evaluate(method, sequence, seed, seconds)
                rows.append(dict(case=name, length=len(sequence),
                                 seed=seed, target_h_fraction=target,
                                 **result))
        by_method = [(m, statistics.mean(r["energy"] for r in rows
                    if r["case"] == name and r["algorithm"] == m)) for m in METHODS]
        print(f"{name} ({len(sequence)}) " + "  ".join(f"{m}={v:.2f}" for m,v in by_method), flush=True)
        _csv(outdir/"detailed.csv", rows)  # checkpoint after each protein
    by_case = summarize(rows, ("case", "length", "algorithm"))
    by_length = summarize(rows, ("length", "algorithm"))
    _csv(outdir/"by_case.csv", by_case)
    _csv(outdir/"by_length.csv", by_length)
    _chart(by_length, outdir)
    wins = ties = losses = 0
    for name, _, _ in cases:
        beam = next(x for x in by_case if x["case"] == name and x["algorithm"] == "Beam")
        bound = next(x for x in by_case if x["case"] == name and x["algorithm"] == "Beam+B&B")
        if bound["mean_energy"] < beam["mean_energy"]:
            wins += 1
        elif bound["mean_energy"] > beam["mean_energy"]:
            losses += 1
        else:
            ties += 1
    print(f"\nB&B vs Beam (case-level mean): {wins} wins / {ties} ties / {losses} losses")
    print(f"Data and graphs: {outdir}")
    print("NOTE: % of upper bound is NOT % of unknown true optimum.")
    print("NOTE: overrun=1 denotes >5% over nominal time budget.")
    return rows, by_case, by_length


def memory_benchmark(tag="memory", seconds=.3, lengths=(20,40,60,80)):
    """Separate profiled runs: timing here is NOT comparable to unprofiled time."""
    outdir = Path("results/optimized")/f"benchmark_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, (name, sequence, _) in enumerate(make_cases(1, 2052, lengths)):
        for method in METHODS:
            tracemalloc.start()
            try:
                result = evaluate(method, sequence, seed=9000+idx,
                                  seconds=seconds)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            rows.append(dict(case=name, length=len(sequence), algorithm=method,
                             energy=result["energy"],
                             peak_python_mb=round(peak/1048576, 4),
                             profiled_seconds=result["seconds"]))
            print(f"memory {name} {method}: {peak/1048576:.3f} MB", flush=True)
    _csv(outdir/"memory.csv", rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 5))
        for method in METHODS:
            subset = [r for r in rows if r["algorithm"] == method]
            ax.plot([r["length"] for r in subset],
                    [r["peak_python_mb"] for r in subset], marker="o", label=method)
        ax.set(xlabel="Protein length", ylabel="Peak traced Python allocations (MB)",
               title="Memory profile (separate, instrumented runs)")
        ax.legend()
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(outdir/"memory.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    print(f"Memory output: {outdir/'memory.csv'}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-per-length", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=2.)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--cohort-seed", type=int, default=2051)
    ap.add_argument("--memory-only", action="store_true")
    args = ap.parse_args()
    if args.memory_only:
        memory_benchmark(tag=args.tag, seconds=args.seconds)
    else:
        benchmark(args.repeats, args.seconds, args.cases_per_length,
                  args.tag, args.cohort_seed)
