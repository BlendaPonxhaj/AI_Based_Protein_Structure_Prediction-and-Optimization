
"""Constraint Programming solver for 2D HP protein folding.

Run:
    python -m src.algorithms.hp_cpsat --sequence HHHH --seconds 5
"""

import argparse
import math
import time
from dataclasses import dataclass
from typing import Optional

from ortools.sat.python import cp_model

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid
from src.algorithms.beam_search import contact_upper_bound


@dataclass
class CpSatResult:
    status: str
    contacts: Optional[int]
    upper_bound: int
    solver_bound: Optional[int]
    proven_optimal: bool
    wall_seconds: float
    solve_seconds: float
    protein: Optional[Protein]
    model_pairs: int


def run(
    sequence: str,
    seconds: float = 2.0,
    seed: int = 123,
    workers: int = 4,
) -> CpSatResult:

    start = time.perf_counter()

    if (
        len(sequence) < 3
        or len(sequence) > 200
        or set(sequence) - {"H", "P"}
    ):
        raise ValueError(
            "Sequence must contain 3..200 letters H/P"
        )

    if seconds <= 0 or workers < 1:
        raise ValueError("Invalid solver parameters")

    n = len(sequence)
    upper_bound = contact_upper_bound(sequence)

    model = cp_model.CpModel()

    side = 2 * n + 1

    x = []
    y = []
    cells = []

    # Define coordinates for every amino acid.
    for i in range(n):

        xi = model.new_int_var(
            -i, i, f"x_{i}"
        )

        yi = model.new_int_var(
            -i, i, f"y_{i}"
        )

        cell = model.new_int_var(
            0, side * side - 1, f"cell_{i}"
        )

        model.add(
            cell == (xi + n) * side + yi + n
        )

        x.append(xi)
        y.append(yi)
        cells.append(cell)

        # Hint: start from a straight valid chain.
        model.add_hint(xi, i)
        model.add_hint(yi, 0)
        model.add_hint(
            cell, (i + n) * side + n
        )

    # No overlapping amino acids.
    model.add_all_different(cells)

    # Eliminate translation and rotation symmetry.
    model.add(x[0] == 0)
    model.add(y[0] == 0)

    model.add(x[1] == 1)
    model.add(y[1] == 0)

    # Eliminate reflection symmetry.
    model.add(y[2] >= 0)

    # Consecutive amino acids must be neighbors.
    directions = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
    ]

    for i in range(n - 1):

        dx = model.new_int_var(
            -1, 1, f"dx_{i}"
        )

        dy = model.new_int_var(
            -1, 1, f"dy_{i}"
        )

        model.add(
            x[i + 1] == x[i] + dx
        )

        model.add(
            y[i + 1] == y[i] + dy
        )

        model.add_allowed_assignments(
            [dx, dy],
            directions
        )

    # Build possible nonconsecutive H-H contacts.
    contacts = []

    for i in range(n):

        if sequence[i] != "H":
            continue

        # On a square lattice, contacts must
        # connect opposite index parities.
        # j >= i+3 excludes chain neighbors.
        for j in range(i + 3, n, 2):

            if sequence[j] != "H":
                continue

            ax = model.new_int_var(
                0, 2 * n, f"abs_x_{i}_{j}"
            )

            ay = model.new_int_var(
                0, 2 * n, f"abs_y_{i}_{j}"
            )

            model.add_abs_equality(
                ax, x[i] - x[j]
            )

            model.add_abs_equality(
                ay, y[i] - y[j]
            )

            touching = model.new_bool_var(
                f"contact_{i}_{j}"
            )

            model.add(
                ax + ay == 1
            ).only_enforce_if(touching)

            # Opposite lattice parities imply
            # Manhattan distance is odd.
            # If not 1, it must be at least 3.
            model.add(
                ax + ay >= 3
            ).only_enforce_if(touching.Not())

            contacts.append(touching)

    model.add(
        sum(contacts) <= upper_bound
    )

    # Maximize H-H contacts = minimize energy.
    model.maximize(sum(contacts))

    solver = cp_model.CpSolver()

    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = seed

    # Reserve time for model construction.
    elapsed = time.perf_counter() - start
    remaining = seconds - elapsed - 0.015

    if remaining <= 0:
        return CpSatResult(
            status="BUILD_TIMEOUT",
            contacts=None,
            upper_bound=upper_bound,
            solver_bound=None,
            proven_optimal=False,
            wall_seconds=time.perf_counter() - start,
            solve_seconds=0.0,
            protein=None,
            model_pairs=len(contacts),
        )

    solver.parameters.max_time_in_seconds = remaining

    solve_start = time.perf_counter()

    status_code = solver.solve(model)

    solve_seconds = time.perf_counter() - solve_start
    status = solver.status_name(status_code)

    protein = None
    achieved = None
    certified = False
    cp_upper = None

    if status_code in (
        cp_model.FEASIBLE,
        cp_model.OPTIMAL,
    ):

        coordinates = tuple(
            (
                solver.value(x[i]),
                solver.value(y[i]),
            )
            for i in range(n)
        )

        protein = Protein(
            sequence,
            coordinates
        )

        if not is_valid(protein):
            raise AssertionError(
                "CP-SAT generated an invalid protein"
            )

        achieved = -energy(protein)

        objective = round(solver.objective_value)

        if achieved != objective:
            raise AssertionError(
                "CP-SAT objective does not match energy"
            )

        if achieved > upper_bound:
            raise AssertionError(
                "Upper bound was violated"
            )

        certified = (
            status_code == cp_model.OPTIMAL
            or achieved == upper_bound
        )

        cp_upper = min(
            upper_bound,
            max(
                achieved,
                math.ceil(
                    solver.best_objective_bound - 1e-6
                ),
            ),
        )

    return CpSatResult(
        status=status,
        contacts=achieved,
        upper_bound=upper_bound,
        solver_bound=cp_upper,
        proven_optimal=certified,
        wall_seconds=time.perf_counter() - start,
        solve_seconds=solve_seconds,
        protein=protein,
        model_pairs=len(contacts),
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sequence",
        default="HHHH"
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=5.0
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=123
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4
    )

    args = parser.parse_args()

    result = run(
        sequence=args.sequence,
        seconds=args.seconds,
        seed=args.seed,
        workers=args.workers,
    )

    print("Status:", result.status)

    print(
        "Contacts:",
        result.contacts,
        "/",
        result.upper_bound,
    )

    print(
        "CP upper bound:",
        result.solver_bound,
    )

    print(
        "Proven optimal:",
        result.proven_optimal,
    )

    print(
        "Wall seconds:",
        round(result.wall_seconds, 4),
    )

    print(
        "Solver seconds:",
        round(result.solve_seconds, 4),
    )

    print(
        "Potential H-H pairs:",
        result.model_pairs,
    )

    if result.protein is not None:

        print(
            "Valid:",
            is_valid(result.protein),
        )

        print(
            "Energy:",
            energy(result.protein),
        )

        print(
            "Coordinates:",
            result.protein.coords,
        )

    else:
        print(
            "No structure found within the time budget."
        )


if __name__ == "__main__":
    main()
