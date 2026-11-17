
"""Experimental segment refolding for 2D HP proteins.

Refold an interior window while keeping the rest of the
backbone fixed. Never accept a worse structure.
"""

from dataclasses import dataclass
from time import perf_counter
import random

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound
from src.algorithms.beam_branch_bound import run as bounded_run

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _dist(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _affected_contacts(protein, start, end):
    """Count H-H contacts touching the selected window."""
    seq, coords = protein.sequence, protein.coords
    by_xy = {p: i for i, p in enumerate(coords)}
    score = 0

    for i in range(start, end + 1):
        if seq[i] != "H":
            continue

        x, y = coords[i]

        for dx, dy in DIRS:
            j = by_xy.get((x + dx, y + dy))

            if (
                j is not None
                and seq[j] == "H"
                and abs(j - i) > 1
                and (
                    j < start
                    or j > end
                    or j < i
                )
            ):
                score += 1

    return score


def _search_window(
    protein,
    start,
    end,
    deadline,
    node_limit
):
    seq, coords = protein.sequence, protein.coords

    left = coords[start - 1]
    right = coords[end + 1]
    length = end - start + 1

    distance = _dist(left, right)

    if (
        distance > length + 1
        or (distance - length - 1) % 2
    ):
        return protein, 0

    outside = {
        p: i
        for i, p in enumerate(coords)
        if not start <= i <= end
    }

    inside = {}
    path = []

    old_score = _affected_contacts(
        protein, start, end
    )

    best_score = old_score
    best_path = None

    nodes = 0
    stopped = False

    def dfs(i, previous, score):
        nonlocal nodes
        nonlocal best_score
        nonlocal best_path
        nonlocal stopped

        if stopped:
            return

        if (
            nodes >= node_limit
            or (
                (nodes & 127) == 0
                and perf_counter() >= deadline
            )
        ):
            stopped = True
            return

        if i > end:
            if (
                _dist(previous, right) == 1
                and score > best_score
            ):
                best_score = score
                best_path = tuple(path)
            return

        x, y = previous

        for dx, dy in DIRS:
            q = (x + dx, y + dy)

            if q in outside or q in inside:
                continue

            remaining = end - i + 1
            d = _dist(q, right)

            if (
                d > remaining
                or (remaining - d) & 1
            ):
                continue

            nodes += 1
            delta = 0

            if seq[i] == "H":
                for ox, oy in DIRS:
                    neighbor = (
                        q[0] + ox,
                        q[1] + oy
                    )

                    j = outside.get(neighbor)

                    if j is None:
                        j = inside.get(neighbor)

                    if (
                        j is not None
                        and seq[j] == "H"
                        and abs(i - j) > 1
                    ):
                        delta += 1

            inside[q] = i
            path.append(q)

            dfs(
                i + 1,
                q,
                score + delta
            )

            path.pop()
            del inside[q]

            if stopped:
                break

    dfs(start, left, 0)

    if best_path is None:
        return protein, nodes

    candidate = Protein(
        seq,
        coords[:start]
        + best_path
        + coords[end + 1:]
    )

    if (
        not is_valid(candidate)
        or energy(candidate) >= energy(protein)
    ):
        raise AssertionError(
            "Invalid or non-improving fold"
        )

    return candidate, nodes


def improve(
    protein,
    seed=0,
    seconds=0.5,
    min_window=4,
    max_window=11,
    node_limit=6000
):
    """Improve a valid structure within a time budget."""

    if not is_valid(protein):
        raise ValueError("Invalid input protein")

    if (
        seconds < 0
        or node_limit < 1
        or min_window < 1
        or max_window < min_window
    ):
        raise ValueError("Invalid parameters")

    deadline = perf_counter() + seconds
    rng = random.Random(seed)

    best = protein

    windows = 0
    improvements = 0
    nodes = 0

    n = protein.length
    max_window = min(max_window, n - 2)

    if max_window < min_window or seconds == 0:
        return best, windows, improvements, nodes

    target = contact_upper_bound(protein.sequence)

    while (
        perf_counter() < deadline
        and -energy(best) < target
    ):
        span = rng.randint(
            min_window,
            max_window
        )

        start = rng.randint(
            1,
            n - span - 1
        )

        candidate, visited = _search_window(
            best,
            start,
            start + span - 1,
            deadline,
            node_limit
        )

        windows += 1
        nodes += visited

        if candidate is not best:
            best = candidate
            improvements += 1

    return best, windows, improvements, nodes


@dataclass(frozen=True)
class RefoldResult:
    protein: Protein
    energy: int
    upper_bound_contacts: int
    seconds: float
    baseline_energy: int
    baseline_seconds: float
    windows: int
    improvements: int
    explored_nodes: int


def run(
    sequence,
    seed=0,
    time_budget_s=2.0,
    beam_width=300,
    baseline_fraction=0.70,
    min_window=4,
    max_window=11,
    node_limit=6000
):
    """Split one soft budget between B&B and refolding."""

    if (
        time_budget_s <= 0
        or not 0 < baseline_fraction <= 1
    ):
        raise ValueError("Invalid time parameters")

    started = perf_counter()

    baseline = bounded_run(
        sequence,
        seed=seed,
        beam_width=beam_width,
        restarts=1000,
        time_budget_s=(
            time_budget_s * baseline_fraction
        ),
        warm_start=True,
        bound_weight=0.07
    )

    remaining = max(
        0.0,
        time_budget_s - (perf_counter() - started)
    )

    best, windows, improvements, nodes = improve(
        baseline.protein,
        seed=seed + 1907,
        seconds=remaining,
        min_window=min_window,
        max_window=max_window,
        node_limit=node_limit
    )

    return RefoldResult(
        best,
        energy(best),
        baseline.upper_bound_contacts,
        perf_counter() - started,
        baseline.energy,
        baseline.seconds,
        windows,
        improvements,
        nodes
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()

    p.add_argument("--sequence", required=True)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument(
        "--baseline-fraction",
        type=float,
        default=0.70
    )

    args = p.parse_args()

    r = run(
        args.sequence.upper(),
        seed=args.seed,
        time_budget_s=args.seconds,
        baseline_fraction=args.baseline_fraction
    )

    print(
        "B&B energy:", r.baseline_energy,
        "Refold energy:", r.energy
    )

    print(
        "Contacts:",
        -r.energy,
        "/",
        r.upper_bound_contacts
    )

    print("Valid:", is_valid(r.protein))
    print("Seconds:", round(r.seconds, 3))
    print("Windows:", r.windows)
    print("Improvements:", r.improvements)
    print("Nodes:", r.explored_nodes)
    print("Coordinates:", r.protein.coords)
