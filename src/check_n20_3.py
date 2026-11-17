
"""Check whether N20_3 can achieve at least 9 H-H contacts."""

import csv
import time
from pathlib import Path

from ortools.sat.python import cp_model

from src.protein import Protein
from src.energy import energy
from src.validation import is_valid


csv_path = Path(
    "results/optimized/efficiency_professor/detailed.csv"
)

with csv_path.open(encoding="utf-8") as f:
    rows = [
        row for row in csv.DictReader(f)
        if row["case"] == "n20_3"
    ]

if not rows:
    raise RuntimeError("Could not find n20_3")

sequence = rows[0]["sequence"]
n = len(sequence)
target = 9

assert n == 20

model = cp_model.CpModel()

side = 2 * n + 1

x = []
y = []
cells = []

for i in range(n):
    xi = model.new_int_var(-i, i, f"x_{i}")
    yi = model.new_int_var(-i, i, f"y_{i}")

    cell = model.new_int_var(
        0, side * side - 1, f"cell_{i}"
    )

    model.add(
        cell == (xi + n) * side + yi + n
    )

    x.append(xi)
    y.append(yi)
    cells.append(cell)

model.add_all_different(cells)

# Symmetry breaking.
model.add(x[0] == 0)
model.add(y[0] == 0)
model.add(x[1] == 1)
model.add(y[1] == 0)
model.add(y[2] >= 0)

directions = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
]

for i in range(n - 1):
    dx = model.new_int_var(-1, 1, f"dx_{i}")
    dy = model.new_int_var(-1, 1, f"dy_{i}")

    model.add(x[i + 1] == x[i] + dx)
    model.add(y[i + 1] == y[i] + dy)

    model.add_allowed_assignments(
        [dx, dy],
        directions
    )

contact_vars = []

for i in range(n):
    if sequence[i] != "H":
        continue

    for j in range(i + 3, n, 2):
        if sequence[j] != "H":
            continue

        ax = model.new_int_var(
            0, 2 * n, f"ax_{i}_{j}"
        )

        ay = model.new_int_var(
            0, 2 * n, f"ay_{i}_{j}"
        )

        model.add_abs_equality(
            ax, x[i] - x[j]
        )

        model.add_abs_equality(
            ay, y[i] - y[j]
        )

        contact = model.new_bool_var(
            f"contact_{i}_{j}"
        )

        # If selected, the H-H pair must be adjacent.
        model.add(
            ax + ay == 1
        ).only_enforce_if(contact)

        contact_vars.append(contact)

# Does a valid fold exist with at least 9 contacts?
model.add(sum(contact_vars) >= target)

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 30
solver.parameters.num_search_workers = 4
solver.parameters.random_seed = 123

start = time.perf_counter()
status_code = solver.solve(model)
elapsed = time.perf_counter() - start

status = solver.status_name(status_code)

print("Sequence:", sequence)
print("Target contacts:", target)
print("Status:", status)
print("Solver seconds:", round(elapsed, 3))

if status_code == cp_model.INFEASIBLE:
    print(
        "PROVEN: No valid fold can achieve 9 or more contacts."
    )
    print(
        "Since Sparse already found 8, optimum = 8."
    )

elif status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    coordinates = tuple(
        (solver.value(x[i]), solver.value(y[i]))
        for i in range(n)
    )

    protein = Protein(sequence, coordinates)

    assert is_valid(protein)

    contacts = -energy(protein)

    assert contacts >= target

    print("Valid:", True)
    print("Contacts found:", contacts)
    print("Energy:", -contacts)
    print("Coordinates:", coordinates)
    print(
        "Sparse's previous 8-contact solution "
        "was not optimal."
    )

else:
    print(
        "Inconclusive: the solver did not prove "
        "feasibility or infeasibility."
    )
