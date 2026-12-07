
from dataclasses import dataclass
from math import isfinite
from random import Random
from time import perf_counter

from src.energy import energy
from src.minwalk_bound import minwalk_upper_bound
from src.protein import Protein, is_valid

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
        removed = sum(self.stats[key] for key in ("pruned", "symmetry", "discarded"))
        return 100 * removed / total

    @property
    def time_to_best_s(self):
        return self.convergence[-1][0]


def solve(sequence, algorithm="HYBRID", seconds=2.0, beam_width=100, seed=42):
    if not 3 <= len(sequence) <= 200 or set(sequence) - {"H", "P"}:
        raise ValueError("Expected 3–200 H/P residues")
    if algorithm not in METHODS:
        raise ValueError("Unknown algorithm")
    if not isfinite(seconds) or seconds <= 0 or beam_width < 1:
        raise ValueError("Invalid time budget or beam width")

    start = perf_counter()
    deadline = start + seconds
    n = len(sequence)
    rng = Random(seed)
    upper = minwalk_upper_bound(sequence)
    best = 0
    best_path = tuple((i, 0) for i in range(n))

    stats = dict.fromkeys((
        "nodes", "generated", "valid", "invalid", "symmetry",
        "pruned", "discarded", "complete", "local_attempts",
        "local_improvements", "search_candidates"
    ), 0)
    convergence = [(0.0, 0)]

    def improve(path, score):
        nonlocal best, best_path
        if score > best:
            best, best_path = score, tuple(path)
            convergence.append((perf_counter() - start, best))

    # Remaining contact capacities by index parity.
    suffix = [[0, 0] for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        suffix[i] = suffix[i + 1].copy()
        if sequence[i] == "H":
            suffix[i][i % 2] += 3 if i in (0, n - 1) else 2

    root = ((0, 0), (1, 0))
    root_h = frozenset(root[i] for i in range(2) if sequence[i] == "H")

    def extra_contacts(q, last, i, hydrophobic):
        if sequence[i] == "P":
            return 0
        return sum(p in hydrophobic for p in neighbors(q) if p != last)

    timed_out = False

    # BRANCH AND BOUND
    def exact():
        path = list(root)
        occupied = set(root)
        hydrophobic = set(root_h)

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
                if not turned and q[1] < 0:
                    stats["symmetry"] += 1
                    continue

                around = neighbors(q)
                adjacent = sum(p in hydrophobic for p in around)
                free = sum(p not in occupied for p in around)
                if i < n - 1 and free == 0:
                    stats["pruned"] += 1
                    continue

                gain = extra_contacts(q, path[-1], i, hydrophobic)
                moves.append((gain, q, adjacent, free))

            moves.sort(key=lambda m: m[0], reverse=True)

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

                dfs(i + 1, score + gain, ne, no, turned or q[1] != 0)

                if is_h:
                    hydrophobic.remove(q)
                occupied.remove(q)
                path.pop()
                if timed_out or best == upper:
                    return

        dfs(2, 0, 3 * (sequence[0] == "H"), 3 * (sequence[1] == "H"), False)

    # BEAM SEARCH
    def beam(stop):
        # State: path, occupied positions, H positions, contacts.
        states = [(root, frozenset(root), root_h, 0)]
        for i in range(2, n):
            candidates = []
            for path, occupied, hydrophobic, score in states:
                if best == upper or perf_counter() >= stop:
                    return
                stats["nodes"] += 1
                for q in neighbors(path[-1]):
                    stats["generated"] += 1
                    if q in occupied:
                        stats["invalid"] += 1
                        continue
                    stats["valid"] += 1
                    if all(p[1] == 0 for p in path) and q[1] < 0:
                        stats["symmetry"] += 1
                        continue

                    gain = extra_contacts(q, path[-1], i, hydrophobic)
                    new_path = path + (q,)
                    new_score = score + gain
                    if i == n - 1:
                        stats["complete"] += 1
                        improve(new_path, new_score)
                        if best == upper:
                            return
                    else:
                        new_h = hydrophobic | {q} if sequence[i] == "H" else hydrophobic
                        candidates.append((new_path, occupied | {q}, new_h, new_score))

            if not candidates:
                return
            rng.shuffle(candidates)
            candidates.sort(key=lambda state: state[3], reverse=True)
            stats["discarded"] += max(0, len(candidates) - beam_width)
            states = candidates[:beam_width]

    # LOCAL SEARCH
    def local_search():
        current = best_path
        score = best
        while best < upper and perf_counter() < deadline:
            stats["local_attempts"] += 1
            stats["generated"] += 1

            # Pivot rotation: rotate the suffix around one residue.
            pivot = rng.randrange(n - 1)
            x, y = current[pivot]
            turn = rng.randrange(1, 4)
            candidate = list(current[:pivot + 1])
            for px, py in current[pivot + 1:]:
                dx, dy = px - x, py - y
                for _ in range(turn):
                    dx, dy = -dy, dx
                candidate.append((x + dx, y + dy))

            protein = Protein(sequence, tuple(candidate))
            if not is_valid(protein):
                stats["invalid"] += 1
                continue
            stats["valid"] += 1
            value = -energy(protein)

            # Equal-energy moves help traverse plateaus.
            if value >= score:
                if value > score:
                    stats["local_improvements"] += 1
                current, score = protein.coords, value
                improve(current, score)

    # ALGORITHM SELECTION
    if upper > 0:
        if algorithm == "EXACT":
            exact()
        else:
            beam(deadline)

        # Valid constructive candidates, including the root.
        # Local search attempts are excluded from this denominator.
        stats["search_candidates"] = stats["valid"] + 1
        if algorithm == "HYBRID":
            local_search()

    optimal = best == upper or (algorithm == "EXACT" and not timed_out)
    return Result(
        Protein(sequence, best_path), best, best if optimal else upper,
        optimal, perf_counter() - start, stats, convergence
    )
