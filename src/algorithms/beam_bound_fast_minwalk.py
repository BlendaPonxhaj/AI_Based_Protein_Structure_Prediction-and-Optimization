
"""Faster implementation of Beam + Branch and Bound.

Only creates full State objects for candidates selected by Beam.
Original beam_branch_bound.py and beam_search.py stay unchanged.
"""

from __future__ import annotations
from src.minwalk_bound import minwalk_upper_bound

from math import sqrt
from time import perf_counter
import random

from src.algorithms.beam_branch_bound import (
    State, Result, DIRS, _initial, _future_capacities
)
from src.algorithms.beam_search import (
    _Partial, _initial as _beam_initial, contact_upper_bound
)
from src.energy import energy
from src.protein import Protein
from src.validation import is_valid


def _beam_grow_fast(sequence, rng, width, compactness_weight, jitter):
    states = [_beam_initial(sequence)]
    counts = [0, 0, 0, 0, 0, 0]

    for idx in range(len(states[0].coords), len(sequence)):
        is_h = sequence[idx] == "H"
        ranked = []

        for state in states:
            counts[0] += 1
            x, y = state.coords[-1]
            occupied = state.occupied
            hydrophobic = state.hydrophobic

            for dx, dy in DIRS:
                counts[1] += 1
                px, py = x + dx, y + dy
                point = (px, py)

                if point in occupied:
                    counts[3] += 1
                    continue

                counts[2] += 1
                adjacent = 0

                if is_h:
                    adjacent = (
                        ((px + 1, py) != (x, y)
                         and (px + 1, py) in hydrophobic)
                        + ((px - 1, py) != (x, y)
                           and (px - 1, py) in hydrophobic)
                        + ((px, py + 1) != (x, y)
                           and (px, py + 1) in hydrophobic)
                        + ((px, py - 1) != (x, y)
                           and (px, py - 1) in hydrophobic)
                    )

                contacts = state.contacts + adjacent
                hc = state.h_count + int(is_h)
                hx = state.hx + (px if is_h else 0)
                hy = state.hy + (py if is_h else 0)
                hs = state.h_sq + (
                    px * px + py * py if is_h else 0
                )

                if hc:
                    rg_sq = max(
                        0.0,
                        hs / hc - (hx / hc)**2 - (hy / hc)**2
                    )
                else:
                    rg_sq = 0.0

                score = (
                    contacts
                    - compactness_weight * sqrt(rg_sq)
                    + jitter * rng.random()
                )

                ranked.append((
                    score, state, point, contacts,
                    hc, hx, hy, hs
                ))

        if not ranked:
            raise RuntimeError(
                "Beam exhausted; increase beam width"
            )

        ranked.sort(
            key=lambda pair: pair[0],
            reverse=True
        )

        counts[4] += max(0, len(ranked) - width)

        states = [
            _Partial(
                s.coords + (point,),
                s.occupied | {point},
                s.hydrophobic | {point}
                if is_h else s.hydrophobic,
                contacts, hc, hx, hy, hs
            )
            for _, s, point, contacts, hc, hx, hy, hs
            in ranked[:width]
        ]

    counts[5] = len(states)

    return max(
        states, key=lambda s: s.contacts
    ), counts


def _grow_fast(
    sequence,
    rng,
    width,
    incumbent,
    global_bound,
    suffix,
    compactness_weight,
    jitter,
    bound_weight,
    deadline
):
    states = [_initial(sequence)]
    counts = [0] * 8
    n = len(sequence)

    for idx in range(len(states[0].coords), n):

        if deadline is not None and perf_counter() >= deadline:
            return None, counts

        ranked = []
        is_h = sequence[idx] == "H"

        future_even, future_odd = suffix[idx + 1]
        future_total = future_even + future_odd

        for state in states:
            counts[0] += 1

            x, y = state.coords[-1]
            occupied = state.occupied
            hydrophobic = state.hydrophobic

            for dx, dy in DIRS:
                counts[1] += 1

                px, py = x + dx, y + dy
                point = (px, py)

                if point in occupied:
                    counts[3] += 1
                    continue

                counts[2] += 1

                if not state.turned and py < 0:
                    counts[4] += 1
                    continue

                n0 = (px + 1, py)
                n1 = (px - 1, py)
                n2 = (px, py + 1)
                n3 = (px, py - 1)

                free = (
                    (n0 not in occupied)
                    + (n1 not in occupied)
                    + (n2 not in occupied)
                    + (n3 not in occupied)
                )

                if idx < n - 1 and free == 0:
                    counts[5] += 1
                    continue

                adjacent_h = (
                    (n0 in hydrophobic)
                    + (n1 in hydrophobic)
                    + (n2 in hydrophobic)
                    + (n3 in hydrophobic)
                )

                oe = state.open_even
                oo = state.open_odd

                if (px + py) & 1:
                    oe -= adjacent_h
                else:
                    oo -= adjacent_h

                if is_h:
                    if idx % 2:
                        oo += free
                    else:
                        oe += free

                contacts = state.contacts + (
                    adjacent_h
                    - int((x, y) in hydrophobic)
                    if is_h else 0
                )

                # Exact same admissible upper-bound formula.
                upper = min(
                    global_bound,
                    contacts + min(
                        oe + future_even,
                        oo + future_odd,
                        future_total
                    )
                )

                if upper <= incumbent:
                    counts[6] += 1
                    continue

                hc = state.h_count + int(is_h)
                hx = state.hx + (px if is_h else 0)
                hy = state.hy + (py if is_h else 0)

                hs = state.h_sq + (
                    px * px + py * py if is_h else 0
                )

                rg = (
                    sqrt(max(
                        0.0,
                        hs / hc - (hx / hc)**2 - (hy / hc)**2
                    ))
                    if hc else 0.0
                )

                score = (
                    contacts
                    - compactness_weight * rg
                    + bound_weight * (upper - contacts)
                    + jitter * rng.random()
                )

                ranked.append((
                    score,
                    state,
                    point,
                    contacts,
                    oe,
                    oo,
                    hc,
                    hx,
                    hy,
                    hs,
                    state.turned or py != 0
                ))

        if not ranked:
            return None, counts

        ranked.sort(
            key=lambda item: item[0],
            reverse=True
        )

        counts[7] += max(0, len(ranked) - width)

        states = [
            State(
                s.coords + (pt,),
                s.occupied | {pt},
                s.hydrophobic | {pt}
                if is_h else s.hydrophobic,
                contact,
                oe,
                oo,
                hc,
                hx,
                hy,
                hs,
                turned
            )
            for (
                _, s, pt, contact, oe, oo,
                hc, hx, hy, hs, turned
            ) in ranked[:width]
        ]

    return max(
        states,
        key=lambda s: s.contacts
    ), counts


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

    if not sequence or set(sequence) - {"H", "P"}:
        raise ValueError(
            "Sequence must contain only H and P"
        )

    if beam_width < 1 or restarts < 1:
        raise ValueError(
            "Beam width and restarts must be positive"
        )

    if time_budget_s is not None and time_budget_s <= 0:
        raise ValueError(
            "Time budget must be positive"
        )

    if min(
        compactness_weight,
        jitter,
        bound_weight
    ) < 0:
        raise ValueError(
            "Ranking parameters must be non-negative"
        )

    started = perf_counter()

    deadline = (
        started + time_budget_s
        if time_budget_s is not None else None
    )

    rng = random.Random(seed)
    bound = minwalk_upper_bound(sequence)

    best = Protein(
        sequence,
        tuple((i, 0) for i in range(len(sequence)))
    )

    best_contacts = -energy(best)

    counts = [0] * 8
    complete = 0
    attempts = 0
    warm_used = False

    if warm_start and (
        deadline is None
        or perf_counter() < deadline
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
                best = Protein(
                    sequence, partial.coords
                )
                best_contacts = partial.contacts

        except RuntimeError:
            pass

    suffix = _future_capacities(sequence)

    for _ in range(restarts):

        if best_contacts == bound:
            break

        if (
            deadline is not None
            and perf_counter() >= deadline
        ):
            break

        candidate, stats = _grow_fast(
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

        counts = [
            a + b for a, b in zip(counts, stats)
        ]

        if candidate is None:
            if (
                deadline is not None
                and perf_counter() >= deadline
            ):
                break
            continue

        attempts += 1
        complete += 1

        if candidate.contacts > best_contacts:
            best = Protein(
                sequence,
                candidate.coords
            )
            best_contacts = candidate.contacts

    final_energy = energy(best)

    if (
        not is_valid(best)
        or final_energy != -best_contacts
    ):
        raise AssertionError(
            "Invalid best structure or contact count"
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


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Optimized 2D HP Beam+B&B"
    )

    p.add_argument("--sequence", required=True)
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=300)

    args = p.parse_args()

    r = run(
        args.sequence.upper(),
        seed=args.seed,
        beam_width=args.width,
        restarts=1000,
        time_budget_s=args.seconds
    )

    print(
        "Energy:", r.energy,
        "| Contacts:",
        -r.energy,
        "/",
        r.upper_bound_contacts
    )
    print(
        "Valid:", is_valid(r.protein),
        "| Seconds:", round(r.seconds, 4)
    )
    print(
        "Generated:", r.generated,
        "| Bound pruned:", r.bound_pruned
    )
    print("Coordinates:", r.protein.coords)

