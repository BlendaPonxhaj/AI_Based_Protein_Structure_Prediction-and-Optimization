
"""Randomized bounded beam search for the square-lattice 2D HP model.

The search constructs self-avoiding walks rather than mutating complete folds.
It is intentionally separate from the original GA/SA implementations so that
results can be compared without changing their published baselines.

All scores are exact incremental *nonconsecutive* H-H contact counts.
The compactness score is a heuristic used only for ranking partial states.
"""

from dataclasses import dataclass
from math import sqrt
import random
from time import perf_counter

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid

Point = tuple[int, int]
_DIRECTIONS: tuple[Point, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True, slots=True)
class _Partial:
    coords: tuple[Point, ...]
    occupied: frozenset[Point]
    hydrophobic: frozenset[Point]
    contacts: int
    h_count: int
    hx: int
    hy: int
    h_sq: int


@dataclass(frozen=True)
class BeamResult:
    protein: Protein
    energy: int
    upper_bound_contacts: int
    reached_upper_bound: bool
    seconds: float
    restarts_completed: int
    expanded_partial_states: int
    generated_partial_states: int
    valid_partial_states: int
    invalid_overlap_candidates: int
    removed_by_beam: int
    complete_valid_structures: int
    # The beam prune rate is NOT the fraction of all possible protein folds.
    beam_prune_rate: float


def contact_upper_bound(sequence: str) -> int:
    """Provable (but sometimes loose) H-H contact upper bound on a 2D lattice.

    The square lattice is bipartite: an H-H contact joins residues with
    opposite sequence index parity. Each internal H has at most two free
    lattice neighbors after its two backbone bonds; terminal Hs have at most
    three. Hence every contact consumes one available slot on *each* parity.
    """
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


def _initial(sequence: str) -> _Partial:
    # Fix the first bond horizontally: translations and rotations are symmetric.
    # Avoid prematurely imposing reflection symmetry in the upper half-plane.
    coords = ((0, 0),) if len(sequence) == 1 else ((0, 0), (1, 0))
    hydrophobic = frozenset(pos for aa, pos in zip(sequence, coords) if aa == "H")
    return _Partial(
        coords=coords,
        occupied=frozenset(coords),
        hydrophobic=hydrophobic,
        contacts=0,
        h_count=len(hydrophobic),
        hx=sum(x for x, _ in hydrophobic),
        hy=sum(y for _, y in hydrophobic),
        h_sq=sum(x*x + y*y for x, y in hydrophobic),
    )


def _grow_once(
    sequence: str,
    rng: random.Random,
    width: int,
    compactness_weight: float,
    jitter: float,
) -> tuple[_Partial, tuple[int, int, int, int, int, int]]:
    """Return best complete walk and search counters."""
    first = _initial(sequence)
    states = [first]
    expanded = generated = valid = overlaps = pruned = 0

    for residue_index in range(len(first.coords), len(sequence)):
        is_h = sequence[residue_index] == "H"
        ranked: list[tuple[float, _Partial]] = []
        for state in states:
            expanded += 1
            x, y = state.coords[-1]
            for dx, dy in _DIRECTIONS:
                generated += 1
                point = (x + dx, y + dy)
                if point in state.occupied:
                    overlaps += 1
                    continue
                valid += 1

                extra_contacts = 0
                if is_h:
                    # The preceding residue is bonded and cannot make a contact.
                    for ndx, ndy in _DIRECTIONS:
                        neighbor = (point[0] + ndx, point[1] + ndy)
                        if neighbor != state.coords[-1] and neighbor in state.hydrophobic:
                            extra_contacts += 1

                h_count = state.h_count + int(is_h)
                hx = state.hx + (point[0] if is_h else 0)
                hy = state.hy + (point[1] if is_h else 0)
                h_sq = state.h_sq + ((point[0]**2 + point[1]**2) if is_h else 0)
                contacts = state.contacts + extra_contacts

                # Radius of gyration of the H beads: use an incremental formula.
                # This is a ranking preference, not a change to the HP energy.
                if h_count:
                    rg_sq = max(
                        0.0,
                        h_sq / h_count - (hx / h_count)**2 - (hy / h_count)**2,
                    )
                else:
                    rg_sq = 0.0
                rank = contacts - compactness_weight*sqrt(rg_sq) + jitter*rng.random()

                next_state = _Partial(
                    coords=state.coords + (point,),
                    occupied=state.occupied | {point},
                    hydrophobic=(state.hydrophobic | {point}) if is_h else state.hydrophobic,
                    contacts=contacts,
                    h_count=h_count,
                    hx=hx,
                    hy=hy,
                    h_sq=h_sq,
                )
                ranked.append((rank, next_state))

        if not ranked:
            raise RuntimeError("Beam exhausted; increase beam width")
        # Only keep the highest-scoring `width` partial walks, not all paths.
        ranked.sort(key=lambda item: item[0], reverse=True)
        pruned += max(0, len(ranked) - width)
        states = [state for _, state in ranked[:width]]

    return max(states, key=lambda state: state.contacts), (
        expanded, generated, valid, overlaps, pruned, len(states)
    )


def run(
    sequence: str,
    seed: int = 0,
    beam_width: int = 500,
    restarts: int = 1,
    compactness_weight: float = 0.2,
    jitter: float = 0.3,
) -> BeamResult:
    """Randomized multi-start beam search with proof-of-optimality stop condition.

    More beam width/restarts normally increases computational effort. Counts
    describe PARTIAL candidate states, not GA/SA full energy evaluations.
    """
    if not sequence or any(c not in "HP" for c in sequence):
        raise ValueError("Sequence must be nonempty and contain only H/P")
    if beam_width < 1 or restarts < 1:
        raise ValueError("beam_width and restarts must be positive")
    if compactness_weight < 0 or jitter < 0:
        raise ValueError("heuristic weights must be nonnegative")

    bound = contact_upper_bound(sequence)
    rng = random.Random(seed)
    counters = [0] * 6
    best = None
    completed = 0
    start = perf_counter()
    for _ in range(restarts):
        candidate, values = _grow_once(
            sequence, rng, beam_width, compactness_weight, jitter
        )
        counters = [a + b for a, b in zip(counters, values)]
        completed += 1
        if best is None or candidate.contacts > best.contacts:
            best = candidate
        if best.contacts == bound:
            break

    assert best is not None
    protein = Protein(sequence, best.coords)
    if not is_valid(protein):
        raise AssertionError("Beam search generated a non-self-avoiding fold")
    exact_e = energy(protein)
    if exact_e != -best.contacts:
        raise AssertionError("Incremental contact score disagrees with energy")
    valid = counters[2]
    return BeamResult(
        protein=protein,
        energy=exact_e,
        upper_bound_contacts=bound,
        reached_upper_bound=(-exact_e == bound),
        seconds=perf_counter() - start,
        restarts_completed=completed,
        expanded_partial_states=counters[0],
        generated_partial_states=counters[1],
        valid_partial_states=valid,
        invalid_overlap_candidates=counters[3],
        removed_by_beam=counters[4],
        complete_valid_structures=counters[5],
        beam_prune_rate=counters[4] / valid if valid else 0.0,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Randomized 2D HP Beam Search")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=500)
    parser.add_argument("--restarts", type=int, default=1)
    args = parser.parse_args()
    out = run(args.sequence.upper(), args.seed, args.width, args.restarts)
    print("Energy:", out.energy)
    print("Contacts:", -out.energy, "/", out.upper_bound_contacts)
    print("Bound proven tight:", out.reached_upper_bound)
    print("Partial candidates generated:", out.generated_partial_states)
    print("Rejected overlaps:", out.invalid_overlap_candidates)
    print("Beam-pruned partial candidates:", out.removed_by_beam)
    print("Seconds:", round(out.seconds, 4))
    print("Coordinates:", out.protein.coords)
