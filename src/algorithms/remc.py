
from math import exp
from time import perf_counter

TEMPERATURES = tuple(
    0.25 * (2.80 / 0.25) ** (i / 15)
    for i in range(16)
)

SWEEP_SIZE = 16

PULL_PROBABILITY = 0.72
PIVOT_PROBABILITY = 0.16

DIRECTIONS = (
    (1, 0), (-1, 0),
    (0, 1), (0, -1)
)


def adjacent(a, b):
    return (
        abs(a[0] - b[0])
        + abs(a[1] - b[1])
        == 1
    )


def count_contacts(path, h_indices, hh_bonds):
    # Reject overlapping or disconnected structures.
    if (
        len(set(path)) != len(path)
        or not all(
            adjacent(a, b)
            for a, b in zip(path, path[1:])
        )
    ):
        return None

    hydrophobic = {
        path[i] for i in h_indices
    }

    # Count each adjacent H-H pair only once.
    return sum(
        ((x + 1, y) in hydrophobic)
        + ((x, y + 1) in hydrophobic)
        for x, y in hydrophobic
    ) - hh_bonds


def pivot_move(path, rng):
    pivot = rng.randrange(len(path) - 1)

    x, y = path[pivot]
    turn = rng.randrange(1, 4)

    candidate = list(path[:pivot + 1])

    for px, py in path[pivot + 1:]:
        dx, dy = px - x, py - y

        if turn == 1:
            dx, dy = -dy, dx
        elif turn == 2:
            dx, dy = -dx, -dy
        else:
            dx, dy = dy, -dx

        candidate.append((x + dx, y + dy))

    return tuple(candidate)


def pull_move(path, rng):
    reverse = rng.choice((False, True))

    if reverse:
        path = path[::-1]

    i = rng.randrange(len(path) - 1)

    x, y = path[i]
    ax, ay = path[i + 1]

    side = rng.choice((-1, 1))

    dx = -side * (ay - y)
    dy = side * (ax - x)

    target = (ax + dx, ay + dy)
    corner = (x + dx, y + dy)

    occupied = set(path)

    if target in occupied:
        return None

    if (
        i > 0
        and corner in occupied
        and corner != path[i - 1]
    ):
        return None

    candidate = list(path)
    candidate[i] = target

    if i > 0 and corner != path[i - 1]:
        candidate[i - 1] = corner

        for j in range(i - 2, -1, -1):
            if adjacent(path[j], candidate[j + 1]):
                break

            candidate[j] = path[j + 2]

    if reverse:
        candidate.reverse()

    return tuple(candidate)


def end_move(path, rng):
    reverse = rng.choice((False, True))

    if reverse:
        path = path[::-1]

    x, y = path[1]
    dx, dy = rng.choice(DIRECTIONS)

    target = (x + dx, y + dy)

    if target in path:
        return None

    candidate = (target,) + path[1:]

    return candidate[::-1] if reverse else candidate


def accept(log_ratio, rng):
    return (
        log_ratio >= 0
        or rng.random() < exp(log_ratio)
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
    h_indices = tuple(
        i for i, residue in enumerate(sequence)
        if residue == "H"
    )

    hh_bonds = sum(
        a == b == "H"
        for a, b in zip(sequence, sequence[1:])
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
        seeds[i % len(seeds)]
        for i in range(len(TEMPERATURES))
    ]

    best = contacts

    while best < upper and perf_counter() < deadline:

        for i, temperature in enumerate(TEMPERATURES):

            for _ in range(SWEEP_SIZE):

                if perf_counter() >= deadline:
                    return

                current, score = replicas[i]
                move = rng.random()

                if move < PULL_PROBABILITY:
                    candidate = pull_move(current, rng)

                elif move < PULL_PROBABILITY + PIVOT_PROBABILITY:
                    candidate = pivot_move(current, rng)

                else:
                    candidate = end_move(current, rng)

                stats["local_attempts"] += 1
                stats["generated"] += 1

                if candidate is None:
                    stats["invalid"] += 1
                    continue

                value = count_contacts(
                    candidate,
                    h_indices,
                    hh_bonds
                )

                if value is None:
                    stats["invalid"] += 1
                    continue

                stats["valid"] += 1

                # Metropolis acceptance.
                if accept((value - score) / temperature, rng):
                    replicas[i] = (candidate, value)

                    if value > score:
                        stats["local_improvements"] += 1

                    if value > best:
                        best = value
                        improve(candidate, value)

                        if best == upper:
                            return

        # Replica exchanges.
        for i in range(len(replicas) - 1):

            if perf_counter() >= deadline:
                return

            a = replicas[i][1]
            b = replicas[i + 1][1]

            log_ratio = (
                1 / TEMPERATURES[i]
                - 1 / TEMPERATURES[i + 1]
            ) * (b - a)

            stats["exchange_attempts"] += 1

            if accept(log_ratio, rng):
                replicas[i], replicas[i + 1] = (
                    replicas[i + 1],
                    replicas[i]
                )

                stats["exchange_accepted"] += 1
