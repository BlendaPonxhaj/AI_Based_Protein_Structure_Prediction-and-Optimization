
from itertools import product

import pytest

from src.algorithms.solver import METHODS, solve
from src.energy import energy
from src.minwalk_bound import minwalk_upper_bound
from src.protein import is_valid, to_hp


@pytest.mark.parametrize("algorithm", METHODS)
@pytest.mark.parametrize(
    "sequence, expected",
    [("HHHH", 1), ("PPPP", 0)]
)
def test_known_structures(algorithm, sequence, expected):

    result = solve(sequence, algorithm, seconds=0.5)

    assert is_valid(result.protein)
    assert result.protein.sequence == sequence
    assert result.contacts == expected
    assert result.energy == energy(result.protein)
    assert result.optimal
    assert result.certified_upper == expected


@pytest.mark.parametrize("algorithm", METHODS)
def test_valid_solution(algorithm):

    sequence = "HPHPPHHPHPPHPHHPPHPH"

    result = solve(
        sequence,
        algorithm,
        seconds=0.1,
        beam_width=50
    )

    assert is_valid(result.protein)
    assert result.protein.sequence == sequence
    assert result.energy == energy(result.protein)

    assert (
        0 <= result.contacts
        <= result.certified_upper
        <= minwalk_upper_bound(sequence)
    )

    assert result.stats["generated"] == (
        result.stats["valid"]
        + result.stats["invalid"]
        + result.stats["no_op"]
    )

    assert result.convergence[-1][1] == result.contacts

    scores = [
        score for _, score in result.convergence
    ]

    assert scores == sorted(scores)

    if result.optimal:
        assert result.contacts == result.certified_upper


def brute_force(sequence):

    n = len(sequence)
    best = 0
    path = [(0, 0)]

    def visit():

        nonlocal best

        if len(path) == n:

            contacts = sum(
                sequence[i] == sequence[j] == "H"
                and abs(path[i][0] - path[j][0])
                + abs(path[i][1] - path[j][1]) == 1

                for i in range(n)
                for j in range(i + 2, n)
            )

            best = max(best, contacts)
            return

        x, y = path[-1]

        for q in (
            (x + 1, y),
            (x - 1, y),
            (x, y + 1),
            (x, y - 1)
        ):

            if q not in path:

                path.append(q)
                visit()
                path.pop()

    visit()

    return best


@pytest.mark.parametrize("n", range(3, 8))
def test_exact_against_brute_force(n):

    for residues in product("HP", repeat=n):

        sequence = "".join(residues)

        expected = brute_force(sequence)

        result = solve(
            sequence,
            "EXACT",
            seconds=2
        )

        assert result.optimal, sequence
        assert result.contacts == expected, sequence
        assert minwalk_upper_bound(sequence) >= expected, sequence
        assert is_valid(result.protein), sequence
        assert energy(result.protein) == -expected, sequence


def test_amino_acid_conversion():

    assert to_hp("ACDE", "amino") == "HHPP"


@pytest.mark.parametrize(
    "sequence",
    ["", "HP", "HELLO"]
)
def test_invalid_sequence(sequence):

    with pytest.raises(ValueError):
        solve(sequence)
