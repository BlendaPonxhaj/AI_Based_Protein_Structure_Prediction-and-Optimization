
"""Adaptive diversity-aware beam search + local search for the square-lattice HP model.

The exact energy remains the number of non-backbone H-H contacts (negative).
Partial H compactness and randomness only rank candidates, never change energy.
All counters for beam expansion refer to partial states, not full energy calls.
"""

from dataclasses import dataclass
from math import sqrt
import random
from time import perf_counter

from src.algorithms.beam_search import (
    _Partial, _DIRECTIONS, _initial, contact_upper_bound, run as classic_beam_run
)
from src.algorithms.local_search import improve
from src.energy import energy
from src.protein import Protein
from src.validation import is_valid


@dataclass(frozen=True)
class AdaptiveResult:
    protein: Protein
    energy: int
    upper_bound_contacts: int
    reached_upper_bound: bool
    seconds: float
    restarts_completed: int
    generated_partial_states: int
    valid_partial_states: int
    invalid_overlap_candidates: int
    beam_pruned_states: int
    expanded_partial_states: int
    complete_valid_structures: int
    local_energy_evaluations: int
    local_improvements: int
    largest_beam_used: int
    warm_start_used: bool

    @property
    def beam_prune_rate(self) -> float:
        # This is NOT the percentage of the entire exponential search space.
        return self.beam_pruned_states / self.valid_partial_states if self.valid_partial_states else 0.0


def _grow_adaptive(
    sequence: str,
    rng: random.Random,
    base_width: int,
    max_width: int,
    compactness_weight: float,
    jitter: float,
    diversity_fraction: float,
    deadline: float | None,
):
    states = [_initial(sequence)]
    counters = [0, 0, 0, 0, 0]  # expanded, generated, valid, overlaps, pruned
    largest_width = 1
    best_contacts_prev = 0
    no_progress = 0

    for residue_index in range(len(states[0].coords), len(sequence)):
        # Don't return incomplete folds as solutions when the time budget ends.
        if deadline is not None and perf_counter() >= deadline:
            return None, counters, largest_width

        is_h = sequence[residue_index] == 'H'
        ranked = []
        for state in states:
            counters[0] += 1
            x, y = state.coords[-1]
            for dx, dy in _DIRECTIONS:
                counters[1] += 1
                point = (x + dx, y + dy)
                if point in state.occupied:
                    counters[3] += 1
                    continue
                counters[2] += 1

                extra = 0
                if is_h:
                    for ndx, ndy in _DIRECTIONS:
                        neighbor = (point[0] + ndx, point[1] + ndy)
                        if neighbor != state.coords[-1] and neighbor in state.hydrophobic:
                            extra += 1

                h_count = state.h_count + int(is_h)
                hx = state.hx + (point[0] if is_h else 0)
                hy = state.hy + (point[1] if is_h else 0)
                h_sq = state.h_sq + (point[0] ** 2 + point[1] ** 2 if is_h else 0)
                contacts = state.contacts + extra
                rg_sq = max(0., h_sq / h_count - (hx / h_count) ** 2 - (hy / h_count) ** 2) if h_count else 0.
                score = contacts - compactness_weight * sqrt(rg_sq) + jitter * rng.random()
                new_state = _Partial(
                    coords=state.coords + (point,),
                    occupied=state.occupied | {point},
                    hydrophobic=state.hydrophobic | {point} if is_h else state.hydrophobic,
                    contacts=contacts, h_count=h_count, hx=hx, hy=hy, h_sq=h_sq,
                )
                ranked.append((score, new_state))

        if not ranked:
            return None, counters, largest_width

        # Grow the beam if the best contact count has stalled; shrink after progress.
        current_best = max(st.contacts for _, st in ranked)
        no_progress = no_progress + 1 if current_best <= best_contacts_prev else 0
        best_contacts_prev = max(current_best, best_contacts_prev)
        width = min(max_width, base_width + max(0, no_progress - 2) * max(1, base_width // 5))

        ranked.sort(key=lambda item: item[0], reverse=True)
        capacity = min(width, len(ranked))
        largest_width = max(largest_width, capacity)
        diversified_count = int(capacity * diversity_fraction)
        elite_count = capacity - diversified_count
        bucket_cap = max(2, (capacity // 25))
        # Always protect the highest-scoring elite before encouraging diversity.
        selected = [st for _, st in ranked[:elite_count]]
        selected_ids = set(range(elite_count))
        bucket_counts = {}

        # Allocate the remaining diversity quota to spatially different folds.
        for i, (_, st) in enumerate(ranked):
            if len(selected) >= capacity:
                break
            if i in selected_ids:
                continue
            endpoint = st.coords[-1]
            direction = (endpoint[0] - st.coords[-2][0], endpoint[1] - st.coords[-2][1])
            bucket = (endpoint[0] // 3, endpoint[1] // 3, direction, st.contacts // 2)
            if bucket_counts.get(bucket, 0) >= bucket_cap:
                continue
            bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
            selected.append(st)
            selected_ids.add(i)

        # Fill remaining slots by score, so diversity never leaves beam slots empty.
        for i, (_, st) in enumerate(ranked):
            if len(selected) >= capacity:
                break
            if i not in selected_ids:
                selected.append(st)

        counters[4] += len(ranked) - len(selected)
        states = selected

    return states, counters, largest_width


def run(
    sequence: str,
    seed: int = 0,
    beam_width: int = 300,
    max_width: int = 600,
    restarts: int = 12,
    local_steps: int = 80,
    time_budget_s: float | None = None,
    compactness_weight: float = 0.2,
    jitter: float = 0.3,
    diversity_fraction: float = 0.2,
    warm_start: bool = True,
    warm_start_width: int = 300,
) -> AdaptiveResult:
    """Run with optional wall-clock budget (checked between beam depth layers).

    A valid straight-line fold is always available. The deadline is soft:
    one expansion layer or local-search phase can slightly exceed it.
    """
    if not sequence or set(sequence) - {'H', 'P'}:
        raise ValueError('Sequence must be nonempty and contain only H/P')
    if beam_width < 1 or max_width < beam_width or warm_start_width < 1 or restarts < 1 or local_steps < 0:
        raise ValueError('Invalid beam widths, restarts or local steps')
    if time_budget_s is not None and time_budget_s <= 0:
        raise ValueError('time_budget_s must be positive')
    if compactness_weight < 0 or jitter < 0 or not 0 <= diversity_fraction <= 1:
        raise ValueError('Invalid heuristic parameters')

    start = perf_counter()
    deadline = start + time_budget_s if time_budget_s is not None else None
    rng = random.Random(seed)
    bound = contact_upper_bound(sequence)

    # Always valid, even if the beam is exhausted or the budget is tiny.
    incumbent = Protein(sequence, tuple((i, 0) for i in range(len(sequence))))
    incumbent_e = 0
    counters = [0] * 5
    completed = complete_folds = local_evals = local_improvements = 0
    max_used = 0
    used_warm_start = False

    # Portfolio safeguard: spend one first attempt on the proven strong classic
    # beam. Adaptive/diverse growth then receives the REMAINING time budget.
    if warm_start and (deadline is None or perf_counter() < deadline):
        try:
            baseline = classic_beam_run(sequence, seed=seed * 100003,
                                        beam_width=warm_start_width, restarts=1)
        except RuntimeError:
            baseline = None  # beam exhaustion; the straight fold remains valid
        if baseline is not None:
            used_warm_start = True
            completed += 1
            complete_folds += baseline.complete_valid_structures
            counters = [
                counters[0] + baseline.expanded_partial_states,
                counters[1] + baseline.generated_partial_states,
                counters[2] + baseline.valid_partial_states,
                counters[3] + baseline.invalid_overlap_candidates,
                counters[4] + baseline.removed_by_beam,
            ]
            max_used = max(max_used, warm_start_width)
            if baseline.energy < incumbent_e:
                incumbent, incumbent_e = baseline.protein, baseline.energy
            if (incumbent_e > -bound and local_steps > 0 and
                    (deadline is None or perf_counter() < deadline)):
                improved, evals = improve(baseline.protein, rng, steps=local_steps)
                local_evals += evals
                improved_e = energy(improved)
                if improved_e < baseline.energy:
                    local_improvements += 1
                if improved_e < incumbent_e:
                    incumbent, incumbent_e = improved, improved_e

    for _ in range(restarts):
        if incumbent_e == -bound:
            break
        if deadline is not None and perf_counter() >= deadline:
            break
        candidates, run_counts, run_width = _grow_adaptive(
            sequence, rng, beam_width, max_width,
            compactness_weight, jitter, diversity_fraction, deadline,
        )
        counters = [a + b for a, b in zip(counters, run_counts)]
        max_used = max(max_used, run_width)
        if candidates is None:
            # If timeout: don't continue with further restarts.
            if deadline is not None and perf_counter() >= deadline:
                break
            continue
        completed += 1
        complete_folds += len(candidates)

        # Refine the top 2 completed folds (energy, not heuristic ranking).
        candidates = sorted(candidates, key=lambda st: st.contacts, reverse=True)
        for partial in candidates[:2]:
            protein = Protein(sequence, partial.coords)
            candidate_e = energy(protein)
            if candidate_e != -partial.contacts:
                raise AssertionError('Incremental contact accounting is incorrect')
            if candidate_e < incumbent_e:
                incumbent, incumbent_e = protein, candidate_e
            if incumbent_e == -bound:
                break
            if local_steps and (deadline is None or perf_counter() < deadline):
                improved, evals = improve(protein, rng, steps=local_steps)
                local_evals += evals
                improved_e = energy(improved)
                if improved_e < candidate_e:
                    local_improvements += 1
                if improved_e < incumbent_e:
                    incumbent, incumbent_e = improved, improved_e
            if incumbent_e == -bound:
                break

    if not is_valid(incumbent) or energy(incumbent) != incumbent_e:
        raise AssertionError('Invalid final fold or inaccurate energy')

    return AdaptiveResult(
        protein=incumbent,
        energy=incumbent_e,
        upper_bound_contacts=bound,
        reached_upper_bound=(incumbent_e == -bound),
        seconds=perf_counter() - start,
        restarts_completed=completed,
        generated_partial_states=counters[1],
        valid_partial_states=counters[2],
        invalid_overlap_candidates=counters[3],
        beam_pruned_states=counters[4],
        expanded_partial_states=counters[0],
        complete_valid_structures=complete_folds,
        local_energy_evaluations=local_evals,
        local_improvements=local_improvements,
        largest_beam_used=max_used,
        warm_start_used=used_warm_start,
    )


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Adaptive Beam Search + Local Search for 2D HP')
    parser.add_argument('--sequence', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--width', type=int, default=300)
    parser.add_argument('--max-width', type=int, default=600)
    parser.add_argument('--restarts', type=int, default=12)
    parser.add_argument('--local-steps', type=int, default=80)
    parser.add_argument('--seconds', type=float, default=None)
    parser.add_argument('--no-warm-start', action='store_true')
    args = parser.parse_args()
    output = run(
        args.sequence.upper(), seed=args.seed, beam_width=args.width,
        max_width=args.max_width, restarts=args.restarts,
        local_steps=args.local_steps, time_budget_s=args.seconds,
        warm_start=not args.no_warm_start,
    )
    print(f'Energy: {output.energy}')
    print(f'Contacts: {-output.energy}/{output.upper_bound_contacts}')
    print(f'Upper bound reached: {output.reached_upper_bound}')
    print(f'Valid: {is_valid(output.protein)}')
    print(f'Seconds: {output.seconds:.3f}')
    print(f'Generated partial states: {output.generated_partial_states}')
    print(f'Overlap rejections: {output.invalid_overlap_candidates}')
    print(f'Beam pruned states: {output.beam_pruned_states}')
    print(f'Local energy evaluations: {output.local_energy_evaluations}')
    print(f'Largest beam used: {output.largest_beam_used}')
    print(f'Warm start used: {output.warm_start_used}')
    print(f'Coordinates: {output.protein.coords}')
