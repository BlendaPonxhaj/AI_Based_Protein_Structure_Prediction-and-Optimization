
"""Beam Search + Simulated Annealing for the 2D HP protein model."""

from dataclasses import dataclass
from math import exp
import random
from time import perf_counter

from src.algorithms.beam_search import contact_upper_bound, run as beam_run
from src.energy import energy
from src.moves import corner_flip, end_move, pivot
from src.protein import Protein
from src.validation import is_valid


@dataclass(frozen=True)
class AnnealResult:
    protein: Protein
    energy: int
    proposals: int
    evaluations: int
    unchanged_proposals: int
    accepted_worse: int
    best_improvements: int


@dataclass(frozen=True)
class HybridResult:
    protein: Protein
    energy: int
    upper_bound_contacts: int
    reached_upper_bound: bool
    seconds: float
    beam_runs: int
    best_beam_energy: int
    beam_partial_generated: int
    beam_overlap_rejections: int
    beam_pruned_states: int
    sa_proposals: int
    sa_energy_evaluations: int
    sa_unchanged_proposals: int
    sa_accepted_worse: int
    sa_best_improvements: int


def anneal_from(
    start: Protein,
    rng: random.Random,
    *,
    steps: int = 500,
    initial_temp: float = 2.5,
    final_temp: float = 0.05,
    deadline: float | None = None,
) -> AnnealResult:

    if steps < 0 or initial_temp <= 0 or final_temp <= 0 or final_temp > initial_temp:
        raise ValueError("Invalid SA steps or temperatures")

    if not is_valid(start):
        raise ValueError("SA requires a valid starting conformation")

    current = best = start
    current_e = best_e = energy(start)

    proposals = 0
    unchanged = 0
    evaluations = 0
    accepted_worse = 0
    improvements = 0

    moves = (pivot, corner_flip, end_move)
    weights = (0.50, 0.30, 0.20)

    for i in range(steps):
        if deadline is not None and perf_counter() >= deadline:
            break

        temperature = initial_temp * (
            final_temp / initial_temp
        ) ** (i / max(1, steps - 1))

        move = rng.choices(moves, weights=weights, k=1)[0]
        candidate = move(current, rng)
        proposals += 1

        if candidate.coords == current.coords:
            unchanged += 1
            continue

        candidate_e = energy(candidate)
        evaluations += 1
        delta = candidate_e - current_e

        if delta <= 0 or rng.random() < exp(-delta / temperature):
            if delta > 0:
                accepted_worse += 1

            current = candidate
            current_e = candidate_e

            if current_e < best_e:
                best = current
                best_e = current_e
                improvements += 1

    return AnnealResult(
        best, best_e, proposals, evaluations,
        unchanged, accepted_worse, improvements
    )


def run(
    sequence: str,
    seed: int = 0,
    *,
    beam_width: int = 300,
    max_beam_runs: int = 1000,
    sa_steps: int = 500,
    initial_temp: float = 2.5,
    final_temp: float = 0.05,
    time_budget_s: float | None = 1.0,
) -> HybridResult:

    if not sequence or set(sequence) - {"H", "P"}:
        raise ValueError("Sequence must use only H/P")

    if beam_width < 1 or max_beam_runs < 1 or sa_steps < 0:
        raise ValueError("Invalid search parameters")

    if time_budget_s is not None and time_budget_s <= 0:
        raise ValueError("time_budget_s must be positive")

    if initial_temp <= 0 or final_temp <= 0 or final_temp > initial_temp:
        raise ValueError("Invalid SA temperatures")

    started = perf_counter()
    deadline = (
        started + time_budget_s
        if time_budget_s is not None else None
    )

    rng = random.Random(seed)
    upper_bound = contact_upper_bound(sequence)

    best = Protein(
        sequence,
        tuple((i, 0) for i in range(len(sequence)))
    )

    best_energy = 0
    best_beam_energy = 0

    beam_runs = 0
    generated = 0
    overlaps = 0
    pruned = 0

    proposals = 0
    evals = 0
    unchanged = 0
    accepted_worse = 0
    improvements = 0

    for attempt in range(max_beam_runs):
        if attempt and deadline is not None and perf_counter() >= deadline:
            break

        if best_energy == -upper_bound:
            break

        try:
            candidate = beam_run(
                sequence,
                seed=seed * 100003 + attempt,
                beam_width=beam_width,
                restarts=1
            )
        except RuntimeError:
            continue

        beam_runs += 1

        generated += candidate.generated_partial_states
        overlaps += candidate.invalid_overlap_candidates
        pruned += candidate.removed_by_beam

        best_beam_energy = min(
            best_beam_energy,
            candidate.energy
        )

        if candidate.energy < best_energy:
            best = candidate.protein
            best_energy = candidate.energy

        if best_energy == -upper_bound:
            break

        if sa_steps == 0 or (
            deadline is not None and perf_counter() >= deadline
        ):
            continue

        refined = anneal_from(
            candidate.protein,
            rng,
            steps=sa_steps,
            initial_temp=initial_temp,
            final_temp=final_temp,
            deadline=deadline
        )

        proposals += refined.proposals
        evals += refined.evaluations
        unchanged += refined.unchanged_proposals
        accepted_worse += refined.accepted_worse
        improvements += refined.best_improvements

        if refined.energy < best_energy:
            best = refined.protein
            best_energy = refined.energy

    if not is_valid(best) or energy(best) != best_energy:
        raise AssertionError(
            "Hybrid returned an invalid structure or incorrect energy"
        )

    return HybridResult(
        best,
        best_energy,
        upper_bound,
        best_energy == -upper_bound,
        perf_counter() - started,
        beam_runs,
        best_beam_energy,
        generated,
        overlaps,
        pruned,
        proposals,
        evals,
        unchanged,
        accepted_worse,
        improvements
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Hybrid Beam Search + Simulated Annealing"
    )

    ap.add_argument("--sequence", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=300)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--sa-steps", type=int, default=500)
    ap.add_argument("--initial-temp", type=float, default=2.5)
    ap.add_argument("--final-temp", type=float, default=0.05)

    args = ap.parse_args()

    r = run(
        args.sequence.upper(),
        seed=args.seed,
        beam_width=args.width,
        time_budget_s=args.seconds,
        sa_steps=args.sa_steps,
        initial_temp=args.initial_temp,
        final_temp=args.final_temp
    )

    print(f"Energy: {r.energy} | contacts: {-r.energy}/{r.upper_bound_contacts}")
    print(f"Upper bound reached: {r.reached_upper_bound}")
    print(f"Best Beam-only energy encountered: {r.best_beam_energy}")
    print(f"Valid: {is_valid(r.protein)} | measured seconds: {r.seconds:.3f}")
    print(f"Beam attempts: {r.beam_runs}; partial states generated: {r.beam_partial_generated}")
    print(f"Overlap rejections: {r.beam_overlap_rejections}; Beam pruning: {r.beam_pruned_states}")
    print(f"SA proposals: {r.sa_proposals}; SA energy evaluations: {r.sa_energy_evaluations}")
    print(f"SA accepted worse moves: {r.sa_accepted_worse}")
    print(f"Coordinates: {r.protein.coords}")
