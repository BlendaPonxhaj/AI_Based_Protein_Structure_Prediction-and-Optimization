
"""Multi-strategy Beam + admissible B&B for 2D HP folding.

Experimental algorithm. The existing B&B remains unchanged.
All policies share one best solution and one soft time budget.
"""

from dataclasses import dataclass
from time import perf_counter
import random

from src.algorithms.beam_search import (
    contact_upper_bound,
    run as classic_run
)
from src.algorithms.beam_branch_bound import (
    Result,
    _future_capacities,
    _grow
)
from src.energy import energy
from src.protein import Protein
from src.validation import is_valid


# compactness_weight, jitter, bound_weight
POLICIES = {
    "baseline": (0.20, 0.30, 0.07),
    "contacts": (0.02, 0.16, 0.02),
    "compact": (0.48, 0.22, 0.07),
    "explore": (0.12, 0.70, 0.11),
}


@dataclass(frozen=True)
class MultiResult(Result):
    strategy_attempts: tuple
    strategy_improvements: tuple


def run(
    sequence: str,
    seed: int = 0,
    beam_width: int = 300,
    restarts: int = 1000,
    time_budget_s: float | None = 2.0,
    warm_start: bool = True,
    stagnation_trigger: int = 2,
    strategies: tuple[str, ...] = (
        "baseline",
        "contacts",
        "compact",
        "explore"
    )
) -> MultiResult:

    if not sequence or set(sequence) - {'H', 'P'}:
        raise ValueError(
            'Sequence must contain only H and P'
        )

    if (
        beam_width < 1
        or restarts < 1
        or stagnation_trigger < 1
    ):
        raise ValueError('Invalid search parameters')

    if time_budget_s is not None and time_budget_s <= 0:
        raise ValueError('Time budget must be positive')

    if (
        not strategies
        or strategies[0] != 'baseline'
        or len(set(strategies)) != len(strategies)
    ):
        raise ValueError(
            'Strategies must be unique and start with baseline'
        )

    if any(s not in POLICIES for s in strategies):
        raise ValueError('Unknown strategy')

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
        tuple(
            (i, 0)
            for i in range(len(sequence))
        )
    )

    best_contacts = -energy(best)

    # expanded, generated, valid, overlaps,
    # symmetry, traps, bound, beam
    counters = [0] * 8

    attempts = 0
    complete = 0
    warm_used = False

    policy_attempts = {
        name: 0 for name in strategies
    }

    policy_gains = {
        name: 0 for name in strategies
    }

    # Classic Beam warm start: only once.
    if warm_start and (
        deadline is None
        or perf_counter() < deadline
    ):
        try:
            warm = classic_run(
                sequence,
                seed=seed * 100003,
                beam_width=beam_width,
                restarts=1
            )

            warm_used = True
            attempts += 1
            complete += warm.complete_valid_structures

            warm_counts = [
                warm.expanded_partial_states,
                warm.generated_partial_states,
                warm.valid_partial_states,
                warm.invalid_overlap_candidates,
                0,
                0,
                0,
                warm.removed_by_beam
            ]

            counters = [
                a + b
                for a, b in zip(counters, warm_counts)
            ]

            if -warm.energy > best_contacts:
                best = warm.protein
                best_contacts = -warm.energy

        except RuntimeError:
            pass

    suffix = _future_capacities(sequence)

    stagnation = 0
    alternative_idx = 0

    for _ in range(restarts):

        if best_contacts >= upper_bound:
            break

        if (
            deadline is not None
            and perf_counter() >= deadline
        ):
            break

        # Switch ranking policy when the baseline
        # stops making improvements.
        if (
            stagnation >= stagnation_trigger
            and len(strategies) > 1
        ):
            policy = strategies[
                1 + alternative_idx % (
                    len(strategies) - 1
                )
            ]

            alternative_idx += 1
            stagnation = 0

        else:
            policy = 'baseline'

        policy_attempts[policy] += 1

        compactness, jitter, bound_weight = (
            POLICIES[policy]
        )

        candidate, counts = _grow(
            sequence,
            rng,
            beam_width,
            best_contacts,
            upper_bound,
            suffix,
            compactness,
            jitter,
            bound_weight,
            deadline
        )

        counters = [
            a + b
            for a, b in zip(counters, counts)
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

            best = Protein(
                sequence,
                candidate.coords
            )

            best_contacts = candidate.contacts

            policy_gains[policy] += 1
            stagnation = 0

        else:
            stagnation += 1

    final_energy = energy(best)

    if (
        not is_valid(best)
        or final_energy != -best_contacts
    ):
        raise AssertionError(
            'Invalid structure or contact count'
        )

    return MultiResult(
        best,
        final_energy,
        upper_bound,
        best_contacts == upper_bound,
        perf_counter() - started,
        attempts,
        *counters,
        complete,
        warm_used,
        tuple(
            (s, policy_attempts[s])
            for s in strategies
        ),
        tuple(
            (s, policy_gains[s])
            for s in strategies
        )
    )


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser(
        description='Multi-strategy Beam + B&B'
    )

    p.add_argument('--sequence', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument(
        '--seconds',
        type=float,
        default=2.0
    )
    p.add_argument(
        '--width',
        type=int,
        default=300
    )
    p.add_argument(
        '--stagnation',
        type=int,
        default=2
    )

    args = p.parse_args()

    result = run(
        args.sequence.upper(),
        seed=args.seed,
        beam_width=args.width,
        time_budget_s=args.seconds,
        stagnation_trigger=args.stagnation
    )

    print('Energy:', result.energy)
    print(
        'Contacts:',
        -result.energy,
        '/',
        result.upper_bound_contacts
    )
    print('Valid:', is_valid(result.protein))
    print('Seconds:', round(result.seconds, 3))
    print(
        'Policy attempts:',
        dict(result.strategy_attempts)
    )
    print(
        'Policy improvements:',
        dict(result.strategy_improvements)
    )
    print('B&B pruned:', result.bound_pruned)
    print('Beam pruned:', result.beam_pruned)
    print('Coordinates:', result.protein.coords)
