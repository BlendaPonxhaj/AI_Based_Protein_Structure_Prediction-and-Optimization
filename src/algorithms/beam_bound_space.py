
"""Experimental Beam + B&B with free-space H-contact guidance.

The heuristic estimates whether an upcoming H residue can reach an
unoccupied cell beside an existing H residue.

It is used only for ranking candidates.
Mathematical pruning continues to use the admissible B&B bound.
"""

from math import sqrt
from time import perf_counter
import random

from src.algorithms.beam_search import (
    contact_upper_bound,
    run as classic_run
)
from src.algorithms.beam_branch_bound import (
    State,
    Result,
    DIRS,
    _initial,
    _future_capacities,
    partial_upper_bound
)
from src.energy import energy
from src.protein import Protein
from src.validation import is_valid


def _potential_next_h(state, sequence, depth, horizon=6):
    n = len(sequence)

    next_h = next(
        (
            i for i in range(depth, min(n, depth + horizon))
            if sequence[i] == 'H'
        ),
        None
    )

    if next_h is None:
        return 0.0

    gap = next_h - depth + 1
    px, py = state.coords[-1]
    targets = {}

    for hx, hy in state.hydrophobic:
        if abs(px - hx) + abs(py - hy) > gap + 1:
            continue

        for dx, dy in DIRS:
            q = (hx + dx, hy + dy)

            if q in state.occupied:
                continue

            d = abs(px - q[0]) + abs(py - q[1])

            if d > gap or (gap - d) % 2:
                continue

            if gap == 1 and (hx, hy) == state.coords[-1]:
                continue

            targets[q] = targets.get(q, 0) + 1

    if not targets:
        return 0.0

    best = max(targets.values())

    return min(best, 3) + 0.10 * min(len(targets), 6)


def _growth_space(state):
    x, y = state.coords[-1]

    return sum(
        (x + dx, y + dy) not in state.occupied
        for dx, dy in DIRS
    )


def _grow(
    sequence,
    rng,
    width,
    incumbent,
    global_bound,
    suffix,
    compactness_weight,
    jitter,
    bound_weight,
    future_weight,
    space_weight,
    horizon,
    deadline
):
    states = [_initial(sequence)]

    # expanded, generated, valid, overlap,
    # symmetry, trap, bound, beam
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

                neighbors = tuple(
                    (point[0] + dx2, point[1] + dy2)
                    for dx2, dy2 in DIRS
                )

                free = sum(
                    pt not in state.occupied
                    for pt in neighbors
                )

                if idx < n - 1 and free == 0:
                    counts[5] += 1
                    continue

                oe = state.open_even
                oo = state.open_odd
                adjacent_h = 0

                for pt in neighbors:
                    if pt in state.hydrophobic:
                        adjacent_h += 1

                        if (pt[0] + pt[1]) & 1:
                            oo -= 1
                        else:
                            oe -= 1

                if is_h:
                    if idx % 2:
                        oo += free
                    else:
                        oe += free

                contacts = state.contacts + (
                    adjacent_h - int(
                        state.coords[-1] in state.hydrophobic
                    )
                    if is_h else 0
                )

                hc = state.h_count + int(is_h)
                hx = state.hx + (point[0] if is_h else 0)
                hy = state.hy + (point[1] if is_h else 0)

                hs = state.h_sq + (
                    point[0]**2 + point[1]**2
                    if is_h else 0
                )

                child = State(
                    state.coords + (point,),
                    state.occupied | {point},
                    state.hydrophobic | {point}
                    if is_h else state.hydrophobic,
                    contacts,
                    oe,
                    oo,
                    hc,
                    hx,
                    hy,
                    hs,
                    state.turned or point[1] != 0,
                )

                upper = partial_upper_bound(
                    child,
                    suffix[idx + 1],
                    global_bound
                )

                if upper <= incumbent:
                    counts[6] += 1
                    continue

                rg = (
                    sqrt(
                        max(
                            0.0,
                            hs / hc -
                            (hx / hc)**2 -
                            (hy / hc)**2
                        )
                    )
                    if hc else 0.0
                )

                score = (
                    contacts
                    - compactness_weight * rg
                    + bound_weight * (upper - contacts)
                    + jitter * rng.random()
                )

                if future_weight:
                    score += future_weight * _potential_next_h(
                        child,
                        sequence,
                        idx + 1,
                        horizon
                    )

                if space_weight and idx < n - 1:
                    score += space_weight * _growth_space(child)

                ranked.append((score, child))

        if not ranked:
            return None, counts

        ranked.sort(
            key=lambda x: x[0],
            reverse=True
        )

        counts[7] += max(0, len(ranked) - width)

        states = [
            child for _, child in ranked[:width]
        ]

    return max(
        states,
        key=lambda s: s.contacts
    ), counts


def run(
    sequence,
    seed=0,
    beam_width=300,
    restarts=1000,
    time_budget_s=1.0,
    warm_start=True,
    compactness_weight=0.2,
    jitter=0.3,
    bound_weight=0.07,
    future_weight=0.15,
    space_weight=0.03,
    horizon=6
):
    if not sequence or set(sequence) - {'H', 'P'}:
        raise ValueError('Only nonempty H/P sequences supported')

    if beam_width < 1 or restarts < 1 or horizon < 1:
        raise ValueError('Invalid search parameters')

    if time_budget_s is not None and time_budget_s <= 0:
        raise ValueError('time_budget_s must be positive')

    if min(
        compactness_weight,
        jitter,
        bound_weight,
        future_weight,
        space_weight
    ) < 0:
        raise ValueError('Heuristic weights cannot be negative')

    started = perf_counter()

    deadline = (
        started + time_budget_s
        if time_budget_s is not None else None
    )

    rng = random.Random(seed)
    bound = contact_upper_bound(sequence)

    best = Protein(
        sequence,
        tuple((i, 0) for i in range(len(sequence)))
    )

    best_contacts = 0
    counts = [0] * 8
    attempts = 0
    complete = 0
    warm_used = False

    if warm_start and (
        deadline is None or perf_counter() < deadline
    ):
        try:
            r = classic_run(
                sequence,
                seed=seed * 100003,
                beam_width=beam_width,
                restarts=1
            )

            warm_used = True
            attempts += 1
            complete += r.complete_valid_structures

            counts = [
                a + b for a, b in zip(counts, [
                    r.expanded_partial_states,
                    r.generated_partial_states,
                    r.valid_partial_states,
                    r.invalid_overlap_candidates,
                    0, 0, 0,
                    r.removed_by_beam,
                ])
            ]

            if -r.energy > best_contacts:
                best = r.protein
                best_contacts = -r.energy

        except RuntimeError:
            pass

    suffix = _future_capacities(sequence)

    for _ in range(restarts):

        if best_contacts == bound:
            break

        if deadline is not None and perf_counter() >= deadline:
            break

        candidate, measured = _grow(
            sequence,
            rng,
            beam_width,
            best_contacts,
            bound,
            suffix,
            compactness_weight,
            jitter,
            bound_weight,
            future_weight,
            space_weight,
            horizon,
            deadline,
        )

        counts = [
            a + b for a, b in zip(counts, measured)
        ]

        if candidate is None:
            if deadline is not None and perf_counter() >= deadline:
                break
            continue

        attempts += 1
        complete += 1

        if candidate.contacts > best_contacts:
            best = Protein(sequence, candidate.coords)
            best_contacts = candidate.contacts

    final_energy = energy(best)

    if not is_valid(best) or final_energy != -best_contacts:
        raise AssertionError(
            'Incorrect final structure or contact count'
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
        description='Experimental Beam+B&B with H space guidance'
    )

    p.add_argument('--sequence', required=True)
    p.add_argument('--seconds', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--width', type=int, default=300)
    p.add_argument('--future-weight', type=float, default=.15)
    p.add_argument('--space-weight', type=float, default=.03)

    args = p.parse_args()

    r = run(
        args.sequence.upper(),
        seed=args.seed,
        beam_width=args.width,
        time_budget_s=args.seconds,
        future_weight=args.future_weight,
        space_weight=args.space_weight
    )

    print('Energy:', r.energy)
    print('Contacts:', -r.energy, '/', r.upper_bound_contacts)
    print('Valid:', is_valid(r.protein))
    print('Seconds:', round(r.seconds, 3))
    print('B&B pruned:', r.bound_pruned)
    print('Beam pruned:', r.beam_pruned)
    print('Coordinates:', r.protein.coords)
