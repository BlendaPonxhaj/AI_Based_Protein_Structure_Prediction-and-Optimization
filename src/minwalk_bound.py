
"""MINWALK-inspired upper bound for 2D HP protein folding.

Based on Giaquinta & Pozzi (2013), Theorem 2.
This implements the upper bound, not the full MINWALK algorithm.
"""

from math import isqrt


def ceil_sqrt(value: int) -> int:
    root = isqrt(value)
    return root + (root * root != value)


def contact_upper_bound(sequence: str) -> int:
    """Calculate the parity-based H-H contact upper bound."""
    if not sequence or any(c not in "HP" for c in sequence):
        raise ValueError("Sequence must be nonempty and contain only H/P")

    if len(sequence) < 3:
        return 0

    capacities = [0, 0]
    last = len(sequence) - 1

    for i, aa in enumerate(sequence):
        if aa == "H":
            capacities[i % 2] += 3 if i in (0, last) else 2

    return min(capacities)


def minwalk_upper_bound(sequence: str) -> int:
    """Combine the parity and geometric contact upper bounds."""
    if not sequence or any(c not in "HP" for c in sequence):
        raise ValueError("Sequence must contain only H/P")

    if len(sequence) < 3:
        return 0

    m = sequence.count("H")
    hh_bonds = sum(sequence[i:i + 2] == "HH" for i in range(len(sequence) - 1))
    p_singlets = sum(sequence[i - 1:i + 2] == "HPH" for i in range(1, len(sequence) - 1))

    area_bound = max(0, 2 * m - hh_bonds - ceil_sqrt(4 * (m + p_singlets)))

    return min(contact_upper_bound(sequence), area_bound)
