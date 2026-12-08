
from random import Random
from time import perf_counter

import pytest

from src.algorithms.remc import (
    accept,
    count_contacts,
    pivot_move,
    replica_exchange
)
from src.algorithms.solver import METHODS, solve
from src.energy import energy
from src.protein import Protein, is_valid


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
    sequence = "HPHPPHHPHPPHPHHPPHPH"
    path = tuple((i, 0) for i in range(len(sequence)))

    stats = dict.fromkeys((
        "local_attempts",
        "generated",
        "invalid",
        "valid",
        "local_improvements",
        "exchange_attempts",
        "exchange_accepted"
    ), 0)

    improvements = []

    replica_exchange(
        sequence,
        path,
        0,
        len(sequence),
        perf_counter() + 0.1,
        Random(42),
        stats,
        lambda p, c: improvements.append((p, c))
    )

    assert stats["local_attempts"] > 0

    assert stats["generated"] == stats["local_attempts"]

    assert stats["generated"] == (
        stats["valid"] + stats["invalid"]
    )

    assert (
        0 <= stats["exchange_accepted"]
        <= stats["exchange_attempts"]
    )

    for path, contacts in improvements:
        protein = Protein(sequence, path)

        assert is_valid(protein)
        assert -energy(protein) == contacts


def test_optimized_contacts():
    path = ((0, 0), (1, 0), (1, 1), (0, 1))

    assert count_contacts(
        path, (0, 1, 2, 3), 3
    ) == 1

    assert count_contacts(
        ((0, 0), (1, 0), (0, 0)),
        (0, 1, 2),
        2
    ) is None

    assert count_contacts(
        ((0, 0), (2, 0), (3, 0)),
        (0, 1, 2),
        2
    ) is None


def test_only_three_methods():
    assert METHODS == ("EXACT", "BEAM", "HYBRID")

    with pytest.raises(ValueError, match="Unknown algorithm"):
        solve("HHHH", "REMC")
