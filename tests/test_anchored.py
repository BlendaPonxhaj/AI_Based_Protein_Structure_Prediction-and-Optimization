
from random import Random
from time import perf_counter

from experiments.benchmark_literature import CASES
from src.algorithms.anchored import anchor_beam, eligible
from src.energy import energy
from src.minwalk_bound import minwalk_upper_bound
from src.protein import Protein, is_valid


def test_anchored_eligibility():
    assert eligible(CASES[7][3])
    assert not eligible(CASES[0][3])
    assert not eligible("P" * 64)


def test_anchored_structure():
    sequence = CASES[7][3]

    stats = dict.fromkeys((
        "nodes",
        "generated",
        "valid",
        "invalid",
        "pruned",
        "discarded",
        "complete",
        "search_candidates"
    ), 0)

    result = anchor_beam(
        sequence,
        width=100,
        endpoint=(1, 0),
        style=0,
        deadline=perf_counter() + 5,
        rng=Random(1),
        stats=stats
    )

    assert result is not None

    path, contacts = result

    protein = Protein(sequence, path)

    assert is_valid(protein)
    assert -energy(protein) == contacts
    assert contacts <= minwalk_upper_bound(sequence)

    assert stats["generated"] == (
        stats["valid"] + stats["invalid"]
    )


def test_anchored_hybrid():
    from src.algorithms.solver import solve

    sequence = CASES[7][3]

    result = solve(
        sequence,
        algorithm="HYBRID",
        seconds=2,
        beam_width=300,
        seed=1
    )

    assert is_valid(result.protein)
    assert -energy(result.protein) == result.contacts
    assert result.contacts <= result.certified_upper
