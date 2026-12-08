from time import perf_counter

import numpy as np
from numba import njit

from src.algorithms.remc import TEMPERATURES, SWEEP_SIZE, accept


@njit(cache=True)
def seed_rng(seed):
    np.random.seed(seed)


@njit(cache=True)
def score_path(path, hydrophobic, grid, stamp):
    n = len(path)
    ox, oy = path[0]
    score = 0

    for i in range(n):
        x = path[i, 0] - ox + n + 1
        y = path[i, 1] - oy + n + 1

        if not (
            1 <= x < grid.shape[0] - 1
            and 1 <= y < grid.shape[1] - 1
        ):
            return -1

        if i and (
            abs(path[i, 0] - path[i - 1, 0])
            + abs(path[i, 1] - path[i - 1, 1])
            != 1
        ):
            return -1

        if abs(grid[x, y]) == stamp:
            return -1

        if hydrophobic[i]:
            score += int(grid[x - 1, y] == stamp)
            score += int(grid[x + 1, y] == stamp)
            score += int(grid[x, y - 1] == stamp)
            score += int(grid[x, y + 1] == stamp)

            if i and hydrophobic[i - 1]:
                score -= 1

            grid[x, y] = stamp

        else:
            grid[x, y] = -stamp

    return score


@njit(cache=True)
def pivot_batch(
    path,
    candidate,
    hydrophobic,
    grid,
    stamp,
    score,
    best,
    temperature,
    attempts
):
    valid = 0
    improvements = 0
    n = len(path)

    for attempt in range(attempts):
        pivot = np.random.randint(n - 1)
        turn = np.random.randint(1, 4)

        x, y = path[pivot]

        candidate[:] = path

        for i in range(pivot + 1, n):
            dx = path[i, 0] - x
            dy = path[i, 1] - y

            if turn == 1:
                dx, dy = -dy, dx

            elif turn == 2:
                dx, dy = -dx, -dy

            else:
                dx, dy = dy, -dx

            candidate[i, 0] = x + dx
            candidate[i, 1] = y + dy

        stamp += 1

        value = score_path(
            candidate,
            hydrophobic,
            grid,
            stamp
        )

        if value < 0:
            continue

        valid += 1
        delta = value - score

        if (
            delta >= 0
            or np.random.random() < np.exp(
                delta / temperature
            )
        ):
            path[:] = candidate
            score = value

            if delta > 0:
                improvements += 1

            if score > best:
                return (
                    score,
                    attempt + 1,
                    valid,
                    improvements,
                    stamp
                )

    return (
        score,
        attempts,
        valid,
        improvements,
        stamp
    )


def warm_up():
    path = np.array(
        [[0, 0], [1, 0], [2, 0]],
        dtype=np.int32
    )

    mask = np.ones(3, dtype=np.bool_)
    grid = np.zeros((9, 9), dtype=np.int32)

    seed_rng(0)

    pivot_batch(
        path,
        path.copy(),
        mask,
        grid,
        0,
        0,
        3,
        1.0,
        1
    )


def replica_exchange(
    sequence,
    path,
    contacts,
    upper,
    deadline,
    rng,
    stats,
    improve,
    initial_states=()
):
    n = len(sequence)

    hydrophobic = np.array(
        [aa == "H" for aa in sequence],
        dtype=np.bool_
    )

    seeds = list(dict.fromkeys([
        (path, contacts),
        *initial_states
    ]))

    seeds.sort(
        key=lambda state: state[1],
        reverse=True
    )

    replicas = [
        np.array(
            seeds[i % len(seeds)][0],
            dtype=np.int32
        )
        for i in range(len(TEMPERATURES))
    ]

    scores = [
        seeds[i % len(seeds)][1]
        for i in range(len(TEMPERATURES))
    ]

    candidate = np.empty(
        (n, 2),
        dtype=np.int32
    )

    grid = np.zeros(
        (2 * n + 3, 2 * n + 3),
        dtype=np.int32
    )

    seed_rng(rng.getrandbits(32))

    stamp = 0
    best = contacts

    while best < upper and perf_counter() < deadline:

        for i, temperature in enumerate(TEMPERATURES):

            remaining = SWEEP_SIZE

            while remaining:

                if perf_counter() >= deadline:
                    return

                if stamp > 2_000_000_000:
                    grid.fill(0)
                    stamp = 0

                (
                    score,
                    attempts,
                    valid,
                    improvements,
                    stamp
                ) = pivot_batch(
                    replicas[i],
                    candidate,
                    hydrophobic,
                    grid,
                    stamp,
                    scores[i],
                    best,
                    temperature,
                    remaining
                )

                scores[i] = score
                remaining -= attempts

                stats["local_attempts"] += attempts
                stats["generated"] += attempts
                stats["valid"] += valid
                stats["invalid"] += attempts - valid
                stats["local_improvements"] += improvements

                if score > best:
                    best = score

                    improve(
                        tuple(map(
                            tuple,
                            replicas[i].tolist()
                        )),
                        best
                    )

                    if best == upper:
                        return

        for i in range(len(replicas) - 1):

            if perf_counter() >= deadline:
                return

            log_ratio = (
                1 / TEMPERATURES[i]
                - 1 / TEMPERATURES[i + 1]
            ) * (
                scores[i + 1] - scores[i]
            )

            stats["exchange_attempts"] += 1

            if accept(log_ratio, rng):

                replicas[i], replicas[i + 1] = (
                    replicas[i + 1],
                    replicas[i]
                )

                scores[i], scores[i + 1] = (
                    scores[i + 1],
                    scores[i]
                )

                stats["exchange_accepted"] += 1