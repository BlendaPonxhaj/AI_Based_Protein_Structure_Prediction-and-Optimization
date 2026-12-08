
from math import sqrt
from time import perf_counter

DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def eligible(sequence):
    return (
        31 <= len(sequence) <= 64
        and sequence[:12].count("H") >= 9
        and sequence[-12:].count("H") >= 9
    )


def anchor_beam(
    sequence, width, endpoint, style,
    deadline, rng, stats
):
    n = len(sequence)
    origin = (0, 0)

    hydrophobic = frozenset(
        p for p, h in zip(
            (origin, endpoint),
            (sequence[0], sequence[-1])
        )
        if h == "H"
    )

    count = len(hydrophobic)
    sx = sum(x for x, y in hydrophobic)
    sy = sum(y for x, y in hydrophobic)
    squares = sum(x*x + y*y for x, y in hydrophobic)

    score = int(
        count == 2
        and sum(map(abs, endpoint)) == 1
    )

    states = [(
        (origin,),
        (endpoint,),
        frozenset((origin, endpoint)),
        hydrophobic,
        score,
        sx,
        sy,
        squares
    )]

    lo, hi = 0, n - 1

    stats["search_candidates"] += 1

    for depth in range(2, n):

        # Bidirectional construction styles.
        if style == 0:
            left = depth % 2 == 0
        elif style == 1:
            left = depth % 4 < 2
        else:
            left = depth < n // 2 or depth % 2 == 0

        idx = lo + 1 if left else hi - 1
        remaining = hi - idx if left else idx - lo

        is_h = sequence[idx] == "H"
        count += is_h

        candidates = []

        for state in states:

            if perf_counter() >= deadline:
                return None

            (
                prefix, suffix, occupied,
                hydrophobic, score,
                sx, sy, squares
            ) = state

            if left:
                prev, other = prefix[-1], suffix[-1]
            else:
                prev, other = suffix[-1], prefix[-1]

            stats["nodes"] += 1

            for dx, dy in DIRECTIONS:

                q = (prev[0] + dx, prev[1] + dy)

                stats["generated"] += 1

                if q in occupied:
                    stats["invalid"] += 1
                    continue

                stats["valid"] += 1
                stats["search_candidates"] += 1

                x, y = q

                distance = (
                    abs(x - other[0])
                    + abs(y - other[1])
                )

                # Chain closure pruning.
                if (
                    distance > remaining
                    or (remaining - distance) % 2
                ):
                    stats["pruned"] += 1
                    continue

                around = (
                    (x + 1, y),
                    (x - 1, y),
                    (x, y + 1),
                    (x, y - 1)
                )

                # Reject trapped partial structures.
                if (
                    remaining > 1
                    and all(p in occupied for p in around)
                ):
                    stats["pruned"] += 1
                    continue

                gain = 0

                if is_h:
                    gain = (
                        sum(p in hydrophobic for p in around)
                        - (prev in hydrophobic)
                        - (
                            remaining == 1
                            and other in hydrophobic
                        )
                    )

                value = score + gain

                # Incremental radius of gyration.
                nx = sx + x if is_h else sx
                ny = sy + y if is_h else sy

                ns = (
                    squares + x*x + y*y
                    if is_h else squares
                )

                rg = (
                    sqrt(max(
                        0.0,
                        ns / count
                        - (nx / count)**2
                        - (ny / count)**2
                    ))
                    if count else 0.0
                )

                # Original Anchored Beam ranking from main.
                rank = (
                    value
                    - 0.2 * rg
                    - 0.1 * distance
                    + 0.7 * rng.random()
                )

                candidates.append((
                    rank, state, q, value,
                    nx, ny, ns
                ))

        if not candidates:
            return None

        candidates.sort(
            key=lambda candidate: candidate[0],
            reverse=True
        )

        stats["discarded"] += max(
            0, len(candidates) - width
        )

        states = []

        # Lazy State Copying.
        for _, state, q, value, nx, ny, ns in candidates[:width]:

            prefix, suffix, occupied, hydrophobic, *_ = state

            states.append((
                prefix + (q,) if left else prefix,
                suffix if left else suffix + (q,),
                occupied | {q},
                hydrophobic | {q} if is_h else hydrophobic,
                value,
                nx,
                ny,
                ns
            ))

        if left:
            lo += 1
        else:
            hi -= 1

    stats["complete"] += len(states)

    prefix, suffix, _, _, score, *_ = max(
        states,
        key=lambda state: state[4]
    )

    return prefix + suffix[::-1], score


def anchored_search(
    sequence, width, deadline,
    rng, stats, improve, upper
):
    # Endpoint positions respecting lattice parity.
    if len(sequence) % 2:
        endpoints = (
            (1, 1), (2, 0), (2, 2),
            (3, 1), (4, 0)
        )
    else:
        endpoints = (
            (1, 0), (2, 1), (3, 0),
            (3, 2), (4, 1), (5, 0)
        )

    best = None
    attempt = 0

    while perf_counter() < deadline:

        result = anchor_beam(
            sequence,
            width,
            endpoints[attempt % len(endpoints)],
            (attempt // len(endpoints)) % 3,
            deadline,
            rng,
            stats
        )

        attempt += 1

        if result is None:
            continue

        path, score = result

        improve(path, score)

        if best is None or score > best[1]:
            best = result

        if score == upper:
            break

    return best
