
from dataclasses import dataclass
from math import isfinite
from random import Random
from time import perf_counter

from src.algorithms.anchored import anchored_search, eligible
from src.minwalk_bound import minwalk_upper_bound
from src.protein import Protein


DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
METHODS = ("EXACT", "BEAM", "HYBRID")


def neighbors(point):
    x, y = point
    return [(x + dx, y + dy) for dx, dy in DIRECTIONS]


@dataclass
class Result:
    protein: Protein
    contacts: int
    certified_upper: int
    optimal: bool
    seconds: float
    stats: dict
    convergence: list

    @property
    def energy(self):
        return -self.contacts

    @property
    def search_reduction_pct(self):
        total = self.stats["search_candidates"]

        if not total:
            return None

        removed = sum(
            self.stats[key]
            for key in ("pruned", "symmetry", "discarded")
        )

        return 100 * removed / total

    @property
    def time_to_best_s(self):
        return self.convergence[-1][0]


def solve(
    sequence,
    algorithm="HYBRID",
    seconds=2.0,
    beam_width=100,
    seed=42
):
    if not 3 <= len(sequence) <= 200 or set(sequence) - {"H", "P"}:
        raise ValueError("Expected 3–200 H/P residues")

    if algorithm not in METHODS:
        raise ValueError("Unknown algorithm")

    if not isfinite(seconds) or seconds <= 0 or beam_width < 1:
        raise ValueError("Invalid time budget or beam width")

    # Compile the Numba engine before starting the search timer.
    if algorithm == "HYBRID":
        from src.algorithms.remc_numba import (
            replica_exchange,
            warm_up
        )

        warm_up()

    start = perf_counter()
    deadline = start + seconds

    n = len(sequence)
    rng = Random(seed)

    upper = minwalk_upper_bound(sequence)

    best = 0
    best_path = tuple((i, 0) for i in range(n))

    stats = dict.fromkeys((
        "nodes",
        "generated",
        "valid",
        "invalid",
        "symmetry",
        "pruned",
        "discarded",
        "complete",
        "local_attempts",
        "local_improvements",
        "search_candidates",
        "exchange_attempts",
        "exchange_accepted"
    ), 0)

    convergence = [(0.0, 0)]

    def improve(path, score):
        nonlocal best, best_path

        if score > best:
            best = score
            best_path = tuple(path)

            convergence.append((
                perf_counter() - start,
                best
            ))

    root = ((0, 0), (1, 0))
    timed_out = False

    # BRANCH AND BOUND

    def exact():
        # Remaining contact capacities by parity.
        suffix = [[0, 0] for _ in range(n + 1)]

        for i in range(n - 1, -1, -1):
            suffix[i] = suffix[i + 1].copy()

            if sequence[i] == "H":
                suffix[i][i % 2] += (
                    3 if i in (0, n - 1) else 2
                )

        path = list(root)
        occupied = set(root)

        hydrophobic = {
            root[i]
            for i in range(2)
            if sequence[i] == "H"
        }

        def dfs(i, score, even, odd, turned):
            nonlocal timed_out

            if best == upper:
                return

            if perf_counter() >= deadline:
                timed_out = True
                return

            stats["nodes"] += 1

            if i == n:
                stats["complete"] += 1
                improve(path, score)
                return

            a, b = suffix[i]

            # Parity-based upper bound.
            if score + min(a + b, even + a, odd + b) <= best:
                stats["pruned"] += 1
                return

            moves = []

            for q in neighbors(path[-1]):
                stats["generated"] += 1

                if q in occupied:
                    stats["invalid"] += 1
                    continue

                stats["valid"] += 1

                # Symmetry reduction.
                if not turned and q[1] < 0:
                    stats["symmetry"] += 1
                    continue

                around = neighbors(q)

                adjacent = sum(
                    p in hydrophobic for p in around
                )

                free = sum(
                    p not in occupied for p in around
                )

                # Reject trapped partial structures.
                if i < n - 1 and free == 0:
                    stats["pruned"] += 1
                    continue

                # Exclude the covalent H-H bond.
                gain = (
                    adjacent - (path[-1] in hydrophobic)
                    if sequence[i] == "H" else 0
                )

                moves.append((
                    gain, q, adjacent, free
                ))

            moves.sort(
                key=lambda move: move[0],
                reverse=True
            )

            for gain, q, adjacent, free in moves:
                is_h = sequence[i] == "H"
                ne, no = even, odd

                if i % 2:
                    ne -= adjacent
                    no += free if is_h else 0
                else:
                    no -= adjacent
                    ne += free if is_h else 0

                path.append(q)
                occupied.add(q)

                if is_h:
                    hydrophobic.add(q)

                dfs(
                    i + 1,
                    score + gain,
                    ne,
                    no,
                    turned or q[1] != 0
                )

                # Backtracking.
                if is_h:
                    hydrophobic.remove(q)

                occupied.remove(q)
                path.pop()

                if timed_out or best == upper:
                    return

        dfs(
            2,
            0,
            3 * (sequence[0] == "H"),
            3 * (sequence[1] == "H"),
            False
        )

    # BEAM SEARCH

    def beam(stop, reverse=False, width=beam_width):
        fold_sequence = (
            sequence[::-1] if reverse else sequence
        )

        fold_h = frozenset(
            root[i]
            for i in range(2)
            if fold_sequence[i] == "H"
        )

        states = [
            (root, frozenset(root), fold_h, 0)
        ]

        initial = None
        stats["search_candidates"] += 1

        for i in range(2, n):
            candidates = []
            is_h = fold_sequence[i] == "H"

            for path, occupied, hydrophobic, score in states:

                if best == upper or perf_counter() >= stop:
                    return initial

                stats["nodes"] += 1
                last = path[-1]

                for q in neighbors(last):
                    stats["generated"] += 1

                    if q in occupied:
                        stats["invalid"] += 1
                        continue

                    stats["valid"] += 1
                    stats["search_candidates"] += 1

                    # Symmetry reduction.
                    if q[1] < 0 and all(p[1] == 0 for p in path):
                        stats["symmetry"] += 1
                        continue

                    gain = 0

                    if is_h:
                        gain = sum(
                            p in hydrophobic
                            for p in neighbors(q)
                            if p != last
                        )

                    new_score = score + gain

                    if i == n - 1:
                        stats["complete"] += 1

                        new_path = path + (q,)

                        original_path = (
                            new_path[::-1]
                            if reverse
                            else new_path
                        )

                        if initial is None or new_score > initial[1]:
                            initial = (
                                original_path,
                                new_score
                            )

                        improve(original_path, new_score)

                        if best == upper:
                            return initial

                        continue

                    # Lazy state copying.
                    candidates.append((
                        path,
                        occupied,
                        hydrophobic,
                        q,
                        new_score
                    ))

            if not candidates:
                break

            # Random tie-breaking between equal scores.
            rng.shuffle(candidates)

            candidates.sort(
                key=lambda candidate: candidate[4],
                reverse=True
            )

            stats["discarded"] += max(
                0, len(candidates) - width
            )

            # Copy only retained candidates.
            states = [
                (
                    path + (q,),
                    occupied | {q},
                    hydrophobic | {q} if is_h else hydrophobic,
                    score
                )
                for path, occupied, hydrophobic, q, score
                in candidates[:width]
            ]

        return initial

    # ALGORITHM SELECTION

    if upper > 0:

        if algorithm == "EXACT":
            exact()

            stats["search_candidates"] = (
                stats["valid"] + 1
            )

        elif algorithm == "BEAM":

            # Obtain an initial solution for large beam widths.
            if beam_width > 300:
                beam(
                    start + 0.4 * seconds,
                    width=100
                )

            if best < upper:
                beam(deadline)

        else:
            # Reserve time for local improvement.
            beam_deadline = start + 0.6 * seconds
            anchor_deadline = start + 0.4 * seconds

            initial_states = []

            # Initial forward beam.
            initial = beam(
                beam_deadline,
                width=min(beam_width, 300)
            )

            if initial is not None:
                initial_states.append(initial)

            # Anchored bidirectional search.
            if (
                best < upper
                and eligible(sequence)
                and perf_counter() < anchor_deadline
            ):
                initial = anchored_search(
                    sequence,
                    beam_width,
                    anchor_deadline,
                    rng,
                    stats,
                    improve,
                    upper
                )

                if initial is not None:
                    initial_states.append(initial)

            # Forward and reverse beam restarts.
            for attempt in range(11):

                if best == upper or perf_counter() >= beam_deadline:
                    break

                initial = beam(
                    beam_deadline,
                    reverse=attempt % 2 == 0
                )

                if initial is not None:
                    initial_states.append(initial)

            # Numba-accelerated REMC.
            if best < upper and perf_counter() < deadline:
                replica_exchange(
                    sequence,
                    best_path,
                    best,
                    upper,
                    deadline,
                    rng,
                    stats,
                    improve,
                    initial_states
                )

    optimal = (
        best == upper
        or (algorithm == "EXACT" and not timed_out)
    )

    return Result(
        Protein(sequence, best_path),
        best,
        best if optimal else upper,
        optimal,
        perf_counter() - start,
        stats,
        convergence
    )
