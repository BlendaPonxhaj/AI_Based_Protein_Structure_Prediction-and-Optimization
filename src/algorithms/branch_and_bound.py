
from dataclasses import dataclass
from math import isqrt, isfinite
from time import perf_counter

from src.protein import Protein
from src.minwalk_bound import minwalk_upper_bound


DIRECTIONS = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1)
)


@dataclass
class ExactResult:
    protein: Protein
    contacts: int
    certified_upper: int
    optimal: bool
    seconds: float
    stats: dict
    convergence: list


def solve_exact(
    sequence,
    seconds=2.0,
    use_minwalk=False
):

    if (
        not 3 <= len(sequence) <= 200
        or set(sequence) - {"H", "P"}
    ):
        raise ValueError(
            "Expected an HP sequence of length 3–200."
        )

    if not isfinite(seconds) or seconds <= 0:
        raise ValueError(
            "Time budget must be positive and finite."
        )

    started = perf_counter()
    deadline = started + seconds

    n = len(sequence)
    h = [aa == "H" for aa in sequence]

    # Remaining contact capacity by parity.

    suffix = [[0, 0] for _ in range(n + 1)]

    for i in range(n - 1, -1, -1):

        suffix[i] = suffix[i + 1].copy()

        if h[i]:

            suffix[i][i % 2] += (
                3 if i in (0, n - 1) else 2
            )

    # Global contact upper bounds.

    count_h = sum(h)

    bonds = sum(
        a and b
        for a, b in zip(h, h[1:])
    )

    pairs = sum(
        h[i] and h[j]
        for i in range(n)
        for j in range(i + 3, n, 2)
    )

    area = 4 * count_h
    root = isqrt(area)

    upper = min(
        *suffix[0],
        pairs,
        2 * count_h
        - bonds
        - root
        - (root * root != area)
    )

    if use_minwalk:

        upper = min(
            upper,
            minwalk_upper_bound(sequence)
        )

    # Remove translation and rotation symmetry.

    path = [(0, 0), (1, 0)]

    occupied = {
        path[i]: h[i]
        for i in range(2)
    }

    # Initial valid solution: straight chain.

    best_path = tuple(
        (i, 0) for i in range(n)
    )

    best = 0
    timed_out = False

    stats = dict.fromkeys(
        (
            "nodes",
            "generated",
            "valid",
            "overlap",
            "symmetry",
            "trapped",
            "bounded",
            "complete"
        ),
        0
    )

    convergence = [{
        "seconds": 0.0,
        "contacts": 0,
        "energy": 0,
        "phase": "EXACT"
    }]

    def dfs(i, contacts, even, odd, turned):

        nonlocal best, best_path, timed_out

        if best == upper:
            return

        if perf_counter() >= deadline:

            timed_out = True
            return

        stats["nodes"] += 1

        # Complete valid conformation.

        if i == n:

            stats["complete"] += 1

            if contacts > best:

                best = contacts
                best_path = tuple(path)

                convergence.append({
                    "seconds":
                        perf_counter() - started,
                    "contacts": best,
                    "energy": -best,
                    "phase": "EXACT"
                })

            return

        # Branch-and-Bound pruning.

        a, b = suffix[i]

        if min(
            upper,
            contacts + min(
                a + b,
                even + a,
                odd + b
            )
        ) <= best:

            stats["bounded"] += 1
            return

        x, y = path[-1]

        moves = []

        for dx, dy in DIRECTIONS:

            stats["generated"] += 1

            q = (x + dx, y + dy)

            # Reject overlapping residues.

            if q in occupied:

                stats["overlap"] += 1
                continue

            stats["valid"] += 1

            # Remove reflection symmetry.

            if not turned and q[1] < 0:

                stats["symmetry"] += 1
                continue

            neighbors = [
                (q[0] + u, q[1] + v)
                for u, v in DIRECTIONS
            ]

            free = sum(
                p not in occupied
                for p in neighbors
            )

            # Reject trapped unfinished chains.

            if i < n - 1 and not free:

                stats["trapped"] += 1
                continue

            adjacent = sum(
                occupied.get(p, False)
                for p in neighbors
            )

            # Exclude the covalent backbone bond.

            extra = (
                adjacent - h[i - 1]
                if h[i]
                else 0
            )

            moves.append(
                (extra, q, adjacent, free)
            )

        # Explore promising candidates first.

        moves.sort(
            key=lambda move: move[0],
            reverse=True
        )

        for extra, q, adjacent, free in moves:

            ne, no = even, odd

            if i % 2:

                ne -= adjacent
                no += free if h[i] else 0

            else:

                no -= adjacent
                ne += free if h[i] else 0

            # Place residue.

            path.append(q)
            occupied[q] = h[i]

            dfs(
                i + 1,
                contacts + extra,
                ne,
                no,
                turned or q[1] != 0
            )

            # Backtrack.

            del occupied[q]
            path.pop()

            if timed_out or best == upper:
                return

    dfs(
        2,
        0,
        3 * h[0],
        3 * h[1],
        False
    )

    optimal = not timed_out or best == upper

    return ExactResult(
        Protein(sequence, best_path),
        best,
        best if optimal else upper,
        optimal,
        perf_counter() - started,
        stats,
        convergence
    )
