
"""Beam Search + admissible Branch-and-Bound for 2D HP protein folding.

Objective: maximize *nonconsecutive* H-H contacts (energy = -contacts).
The partial upper bound uses currently exposed H neighbor slots plus the
maximum remaining H contact capacity on each bipartite lattice parity.
A state is pruned only if it cannot BEAT an already completed valid fold.

This is not exhaustive B&B: a bounded beam also discards candidates by rank,
so optimality is certified only when a proven global upper bound is reached.
"""
from dataclasses import dataclass
from math import sqrt
from time import perf_counter
import random

from src.algorithms.beam_search import contact_upper_bound, run as classic_run
from src.energy import energy
from src.protein import Protein
from src.validation import is_valid

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True, slots=True)
class State:
    coords: tuple
    occupied: frozenset
    hydrophobic: frozenset
    contacts: int
    open_even: int
    open_odd: int
    h_count: int
    hx: int
    hy: int
    h_sq: int
    turned: bool


@dataclass(frozen=True)
class Result:
    protein: Protein
    energy: int
    upper_bound_contacts: int
    reached_upper_bound: bool
    seconds: float
    completed_restarts: int
    expanded: int
    generated: int
    valid: int
    invalid_overlaps: int
    symmetry_pruned: int
    trapped_pruned: int
    bound_pruned: int
    beam_pruned: int
    complete_structures: int
    warm_start_used: bool


def _neighbors(x, y):
    return ((x + dx, y + dy) for dx, dy in DIRS)


def _future_capacities(sequence):
    """suffix[d][p] bounds H non-backbone slots in indices >= d, parity p."""
    n = len(sequence)
    suffix = [[0, 0] for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        suffix[i] = suffix[i + 1].copy()
        if sequence[i] == 'H':
            suffix[i][i % 2] += 3 if i in (0, n - 1) else 2
    return suffix


def _initial(sequence):
    coords = ((0, 0),) if len(sequence) == 1 else ((0, 0), (1, 0))
    occupied = frozenset(coords)
    h = frozenset(pt for pt, aa in zip(coords, sequence) if aa == 'H')
    opened = [0, 0]
    for x, y in h:
        opened[(x + y) & 1] += sum(pt not in occupied for pt in _neighbors(x, y))
    return State(coords, occupied, h, 0, opened[0], opened[1], len(h),
                 sum(x for x, _ in h), sum(y for _, y in h),
                 sum(x*x + y*y for x, y in h), False)


def partial_upper_bound(state, remaining_caps, global_bound):
    """Admissible max *total* contacts attainable by completing this prefix.

    Every new H-H edge consumes at least one slot from a future H.
    Every edge connects opposite chessboard colors. A placed H can only
    connect to a future H through one of its currently empty neighbor cells.
    """
    a, b = remaining_caps
    additional = min(state.open_even + a, state.open_odd + b, a + b)
    return min(global_bound, state.contacts + additional)


def _grow(sequence, rng, width, incumbent_contacts, global_bound, suffix,
          compactness_weight, jitter, bound_weight, deadline):
    states = [_initial(sequence)]
    counts = [0] * 8
    n = len(sequence)

    for idx in range(len(states[0].coords), n):
        if deadline is not None and perf_counter() >= deadline:
            return None, counts

        ranked = []
        is_h = sequence[idx] == 'H'

        for state in states:
            counts[0] += 1
            x, y = state.coords[-1]

            for dx, dy in DIRS:
                counts[1] += 1
                point = (x + dx, y + dy)

                if point in state.occupied:
                    counts[3] += 1
                    continue

                counts[2] += 1

                if not state.turned and point[1] < 0:
                    counts[4] += 1
                    continue

                neighbors = tuple(_neighbors(*point))
                free = sum(pt not in state.occupied for pt in neighbors)

                if idx < n - 1 and free == 0:
                    counts[5] += 1
                    continue

                new_even, new_odd = state.open_even, state.open_odd
                adjacent_h = 0

                for pt in neighbors:
                    if pt in state.hydrophobic:
                        adjacent_h += 1
                        if (pt[0] + pt[1]) & 1:
                            new_odd -= 1
                        else:
                            new_even -= 1

                if is_h:
                    if idx % 2:
                        new_odd += free
                    else:
                        new_even += free

                contacts = state.contacts + (
                    adjacent_h - int(state.coords[-1] in state.hydrophobic)
                    if is_h else 0
                )

                h_count = state.h_count + int(is_h)
                hx = state.hx + (point[0] if is_h else 0)
                hy = state.hy + (point[1] if is_h else 0)
                h_sq = state.h_sq + (
                    point[0]**2 + point[1]**2 if is_h else 0
                )

                child = State(
                    state.coords + (point,),
                    state.occupied | {point},
                    state.hydrophobic | {point} if is_h else state.hydrophobic,
                    contacts,
                    new_even,
                    new_odd,
                    h_count,
                    hx,
                    hy,
                    h_sq,
                    state.turned or point[1] != 0,
                )

                upper = partial_upper_bound(
                    child, suffix[idx + 1], global_bound
                )

                if upper <= incumbent_contacts:
                    counts[6] += 1
                    continue

                rg = sqrt(max(
                    0.0,
                    h_sq / h_count - (hx / h_count)**2 - (hy / h_count)**2
                )) if h_count else 0.0

                score = (
                    contacts
                    - compactness_weight * rg
                    + bound_weight * (upper - contacts)
                    + jitter * rng.random()
                )

                ranked.append((score, child))

        if not ranked:
            return None, counts

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        counts[7] += max(0, len(ranked) - width)
        states = [child for _, child in ranked[:width]]

    return max(states, key=lambda state: state.contacts), counts


def run(
    sequence: str,
    seed: int = 0,
    beam_width: int = 300,
    restarts: int = 12,
    time_budget_s: float | None = 1.0,
    warm_start: bool = True,
    compactness_weight: float = 0.2,
    jitter: float = 0.3,
    bound_weight: float = 0.07
) -> Result:

    if not sequence or set(sequence) - {'H', 'P'}:
        raise ValueError('Sequence must contain only H and P')

    if beam_width < 1 or restarts < 1:
        raise ValueError('Beam width and restarts must be positive')

    if time_budget_s is not None and time_budget_s <= 0:
        raise ValueError('Time budget must be positive')

    if min(compactness_weight, jitter, bound_weight) < 0:
        raise ValueError('Ranking parameters must be non-negative')

    started = perf_counter()
    deadline = started + time_budget_s if time_budget_s is not None else None

    rng = random.Random(seed)
    bound = contact_upper_bound(sequence)

    best = Protein(
        sequence,
        tuple((i, 0) for i in range(len(sequence)))
    )

    best_contacts = -energy(best)
    counts = [0] * 8
    complete = attempts = 0
    warm_used = False

    if warm_start and (deadline is None or perf_counter() < deadline):
        try:
            baseline = classic_run(
                sequence,
                seed=seed * 100003,
                beam_width=beam_width,
                restarts=1
            )

            warm_used = True
            attempts += 1
            complete += baseline.complete_valid_structures

            counts = [
                a + b for a, b in zip(counts, [
                    baseline.expanded_partial_states,
                    baseline.generated_partial_states,
                    baseline.valid_partial_states,
                    baseline.invalid_overlap_candidates,
                    0, 0, 0,
                    baseline.removed_by_beam,
                ])
            ]

            if -baseline.energy > best_contacts:
                best = baseline.protein
                best_contacts = -baseline.energy

        except RuntimeError:
            pass

    suffix = _future_capacities(sequence)

    for _ in range(restarts):
        if best_contacts == bound:
            break

        if deadline is not None and perf_counter() >= deadline:
            break

        outcome, stats = _grow(
            sequence,
            rng,
            beam_width,
            best_contacts,
            bound,
            suffix,
            compactness_weight,
            jitter,
            bound_weight,
            deadline
        )

        counts = [a + b for a, b in zip(counts, stats)]

        if outcome is None:
            if deadline is not None and perf_counter() >= deadline:
                break
            continue

        attempts += 1
        complete += 1

        if outcome.contacts > best_contacts:
            best = Protein(sequence, outcome.coords)
            best_contacts = outcome.contacts

    final_energy = energy(best)

    if not is_valid(best) or final_energy != -best_contacts:
        raise AssertionError(
            'Invalid best structure or incorrect contact count'
        )

    return Result(
        best,
        final_energy,
        bound,
        best_contacts == bound,
        perf_counter() - started,
        attempts,
        *counts,
        complete,
        warm_used
    )


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser(
        description='Beam Search + Branch and Bound (2D HP)'
    )

    p.add_argument('--sequence', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--width', type=int, default=300)
    p.add_argument('--restarts', type=int, default=12)
    p.add_argument('--seconds', type=float, default=1.0)
    p.add_argument('--no-warm-start', action='store_true')

    args = p.parse_args()

    out = run(
        args.sequence.upper(),
        seed=args.seed,
        beam_width=args.width,
        restarts=args.restarts,
        time_budget_s=args.seconds,
        warm_start=not args.no_warm_start
    )

    print(f'Energy: {out.energy} | H-H contacts: {-out.energy}/{out.upper_bound_contacts}')
    print(f'Upper bound reached: {out.reached_upper_bound}')
    print(f'Valid: {is_valid(out.protein)} | Seconds: {out.seconds:.3f}')
    print(f'Generated: {out.generated} | Overlaps: {out.invalid_overlaps}')
    print(f'Symmetry pruned: {out.symmetry_pruned} | Traps pruned: {out.trapped_pruned}')
    print(f'Bound pruned: {out.bound_pruned} | Beam pruned: {out.beam_pruned}')
    print(f'Completed restarts: {out.completed_restarts} | Warm start: {out.warm_start_used}')
    print('Coordinates:', out.protein.coords)
