
from random import Random

from src.algorithms.remc import accept, pivot_move, pull_move
from src.algorithms.solver import solve


def test_pivot_preserves_connectivity():
    rng = Random(42)
    path = tuple((i, 0) for i in range(10))

    for _ in range(100):
        candidate = pivot_move(path, rng)

        assert len(candidate) == len(path)

        assert all(
            abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
            for a, b in zip(candidate, candidate[1:])
        )


def test_metropolis_acceptance():
    rng = Random(42)

    assert accept(0, rng)
    assert accept(1, rng)
    assert not accept(-1000, rng)


def test_remc_statistics():
    result = solve(
        "HPHPPHHPHPPHPHHPPHPH",
        "REMC",
        seconds=0.1
    )

    stats = result.stats

    assert result.search_reduction_pct is None
    assert stats["search_candidates"] == 0
    assert stats["generated"] == stats["local_attempts"]

    assert (
        0 <= stats["exchange_accepted"]
        <= stats["exchange_attempts"]
    )

def test_pull_preserves_validity():
    rng = Random(42)
    path = tuple((i, 0) for i in range(30))

    successful_moves = 0

    for _ in range(1000):
        candidate = pull_move(path, rng)

        if candidate is None:
            continue

        assert candidate != path
        assert len(candidate) == len(path)
        assert len(set(candidate)) == len(candidate)

        assert all(
            abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
            for a, b in zip(candidate, candidate[1:])
        )

        path = candidate
        successful_moves += 1

    assert successful_moves > 0
