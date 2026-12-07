
from itertools import product

import pytest

from src.algorithms.solver import METHODS, solve
from src.energy import energy
from src.minwalk_bound import minwalk_upper_bound
from src.protein import is_valid, to_hp


def brute_force(sequence):
    path = [(0, 0), (1, 0)]
    occupied = set(path)
    best = 0

    def search():
        nonlocal best

        if len(path) == len(sequence):
            contacts = sum(
                sequence[i] == sequence[j] == "H"
                and abs(path[i][0] - path[j][0])
                + abs(path[i][1] - path[j][1]) == 1
                for i in range(len(path))
                for j in range(i + 2, len(path))
            )

            best = max(best, contacts)
            return

        x, y = path[-1]

        for dx, dy in (
            (1, 0), (0, 1), (-1, 0), (0, -1)
        ):
            q = (x + dx, y + dy)

            if q not in occupied:
                path.append(q)
                occupied.add(q)

                search()

                occupied.remove(q)
                path.pop()

    search()
    return best


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "sequence, expected",
    [("HHHH", 1), ("PPPP", 0)]
)
def test_known_structures(method, sequence, expected):

    result = solve(sequence, method, seconds=1)

    assert is_valid(result.protein)
    assert result.contacts == expected
    assert result.energy == energy(result.protein)
    assert result.optimal
    assert result.certified_upper == expected

    if expected == 0:
        assert result.search_reduction_pct is None
        assert result.time_to_best_s == 0


@pytest.mark.parametrize("method", METHODS)
def test_algorithm_statistics(method):

    sequence = "HPHPPHHPHPPHPHHPPHPH"

    result = solve(
        sequence,
        method,
        seconds=0.3
    )

    stats = result.stats

    assert is_valid(result.protein)
    assert result.protein.sequence == sequence
    assert result.energy == energy(result.protein)

    assert (
        0 <= result.contacts
        <= result.certified_upper
        <= minwalk_upper_bound(sequence)
    )

    assert (
        stats["generated"]
        == stats["valid"] + stats["invalid"]
    )

    if result.search_reduction_pct is not None:

        assert 0 <= result.search_reduction_pct <= 100

        removed = (
            stats["pruned"]
            + stats["symmetry"]
            + stats["discarded"]
        )

        assert result.search_reduction_pct == pytest.approx(
            100 * removed / stats["search_candidates"]
        )

    times, contacts = zip(*result.convergence)

    assert list(times) == sorted(times)
    assert list(contacts) == sorted(contacts)
    assert contacts[-1] == result.contacts

    assert result.time_to_best_s == times[-1]

    assert (
        0 <= result.time_to_best_s <= result.seconds
    )


def test_exact_against_brute_force():

    for n in range(3, 8):

        for residues in product("HP", repeat=n):

            sequence = "".join(residues)

            result = solve(
                sequence,
                "EXACT",
                seconds=1
            )

            assert result.optimal, sequence

            assert (
                result.contacts
                == brute_force(sequence)
            ), sequence


@pytest.mark.parametrize(
    "sequence",
    ["", "HP", "HELLO"]
)
def test_invalid_sequence(sequence):

    with pytest.raises(ValueError):
        solve(sequence)


def test_amino_conversion():

    assert to_hp("ACDE", "amino") == "HHPP"
