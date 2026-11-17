
"""Experimental adaptive-width Beam + B&B Fast.

Reuses the original Fast growth and admissible bound.
Only changes the beam width between restarts.
Do not modify beam_bound_fast.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import random

from src.algorithms.beam_bound_fast import (
    _beam_grow_fast,
    _grow_fast,
)
from src.algorithms.beam_branch_bound import (
    Result,
    _future_capacities,
)
from src.algorithms.beam_search import contact_upper_bound
from src.energy import energy
from src.protein import Protein
from src.validation import is_valid


@dataclass(frozen=True)
class AdaptiveFastResult(Result):
    widths_attempted: tuple[int, ...]
    width_improvements: tuple[tuple[int, int], ...]


def choose_width(
    stagnation,
    base_width=300,
    alternatives=(450, 150, 600),
    patience=1,
):
    """Choose a new width after non-improving restarts."""
    if stagnation < patience or not alternatives:
        return base_width

    index = (stagnation - patience) % len(alternatives)
    return alternatives[index]


def run(
    sequence: str,
    seed: int = 0,
    beam_width: int = 300,
    restarts: int = 1000,
    time_budget_s: float | None = 2.0,
    warm_start: bool = True,
    compactness_weight: float = 0.2,
    jitter: float = 0.3,
    bound_weight: float = 0.07,
    patience: int = 1,
    alternative_widths: tuple[int, ...] = (450, 150, 600),
) -> AdaptiveFastResult:

    if not sequence or set(sequence) - {"H", "P"}:
        raise ValueError("Sequence must contain only H/P")

    if beam_width < 1 or restarts < 1 or patience < 1:
        raise ValueError("Invalid width, restarts, or patience")

    if any(
        not isinstance(w, int) or w < 1
        for w in alternative_widths
    ):
        raise ValueError("Alternative widths must be positive")

    if time_budget_s is not None and time_budget_s <= 0:
        raise ValueError("Time budget must be positive")

    if min(compactness_weight, jitter, bound_weight) < 0:
        raise ValueError("Heuristic weights must be nonnegative")

    started = perf_counter()

    deadline = (
        started + time_budget_s
        if time_budget_s is not None
        else None
    )

    rng = random.Random(seed)
    upper_bound = contact_upper_bound(sequence)

    best = Protein(
        sequence,
        tuple((i, 0) for i in range(len(sequence)))
    )

    best_contacts = -energy(best)

    # expanded, generated, valid, overlap,
    # symmetry, trap, bound, beam
    counts = [0] * 8

    complete = 0
    attempts = 0
    warm_used = False

    width_history = []
    improvements = {}

    # Same warm-start implementation as Fast.
    if warm_start and (
        deadline is None or perf_counter() < deadline
    ):
        try:
            warm_rng = random.Random(seed * 100003)

            partial, warm_counts = _beam_grow_fast(
                sequence,
                warm_rng,
                beam_width,
                compactness_weight,
                jitter
            )

            warm_used = True
            attempts += 1
            complete += warm_counts[5]

            counts = [
                a + b
                for a, b in zip(counts, [
                    warm_counts[0],
                    warm_counts[1],
                    warm_counts[2],
                    warm_counts[3],
                    0,
                    0,
                    0,
                    warm_counts[4]
                ])
            ]

            if partial.contacts > best_contacts:
                best = Protein(sequence, partial.coords)
                best_contacts = partial.contacts

        except RuntimeError:
            pass

    suffix = _future_capacities(sequence)
    stagnation = 0

    for _ in range(restarts):

        if best_contacts == upper_bound:
            break

        if (
            deadline is not None
            and perf_counter() >= deadline
        ):
            break

        width = choose_width(
            stagnation,
            beam_width,
            alternative_widths,
            patience
        )

        width_history.append(width)

        candidate, stats = _grow_fast(
            sequence,
            rng,
            width,
            best_contacts,
            upper_bound,
            suffix,
            compactness_weight,
            jitter,
            bound_weight,
            deadline
        )

        counts = [
            a + b for a, b in zip(counts, stats)
        ]

        if candidate is None:
            if (
                deadline is not None
                and perf_counter() >= deadline
            ):
                break

            stagnation += 1
            continue

        attempts += 1
        complete += 1

        if candidate.contacts > best_contacts:
            best = Protein(sequence, candidate.coords)
            best_contacts = candidate.contacts

            improvements[width] = (
                improvements.get(width, 0) + 1
            )

            stagnation = 0

        else:
            stagnation += 1

    final_energy = energy(best)

    if (
        not is_valid(best)
        or final_energy != -best_contacts
    ):
        raise AssertionError(
            "Invalid structure or inconsistent energy"
        )

    return AdaptiveFastResult(
        best,
        final_energy,
        upper_bound,
        best_contacts == upper_bound,
        perf_counter() - started,
        attempts,
        *counts,
        complete,
        warm_used,
        tuple(width_history),
        tuple(sorted(improvements.items())),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Adaptive Beam + B&B Fast"
    )

    p.add_argument("--sequence", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--width", type=int, default=300)
    p.add_argument("--patience", type=int, default=1)

    args = p.parse_args()

    r = run(
        args.sequence.upper(),
        seed=args.seed,
        beam_width=args.width,
        patience=args.patience,
        time_budget_s=args.seconds
    )

    print(
        "Energy:", r.energy,
        "| Contacts:", -r.energy,
        "/", r.upper_bound_contacts
    )

    print("Valid:", is_valid(r.protein))
    print("Seconds:", round(r.seconds, 4))
    print("Restart widths attempted:", r.widths_attempted)
    print(
        "Improvements by width:",
        dict(r.width_improvements)
    )
    print("Generated:", r.generated)
    print("Bound pruned:", r.bound_pruned)
