import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from experiments.benchmark_literature import CASES
from src.algorithms.solver import METHODS, solve
from src.minwalk_bound import minwalk_upper_bound
from src.protein import is_valid, to_hp


ALGORITHMS = {
    "EXACT": "Branch and Bound",
    "BEAM": "Beam Search",
    "HYBRID": "Hybrid (Beam + REMC)",
}

RESULTS = Path(__file__).resolve().parent / "results" / "final"


def show_structure(results, hp, reference, strength, memory):
    method = st.selectbox(
        "Displayed algorithm",
        list(results),
        format_func=ALGORITHMS.get
    )

    result = results[method]

    metrics = [
        ("Energy", f"{strength * result.energy:.2f}"),
        ("H-H contacts", result.contacts),
        ("Certified upper bound", result.certified_upper),
        ("Runtime", f"{result.seconds:.4f} s"),
    ]

    if method in memory:
        metrics.append(
            ("Peak Python memory", f"{memory[method]:.3f} MiB")
        )

    for column, (label, value) in zip(
        st.columns(len(metrics)), metrics
    ):
        column.metric(label, value)

    if method in memory:
        st.caption(
            "Memory measured in a separate profiled execution."
        )

    if result.optimal:
        st.success("Optimal solution certified.")
    else:
        st.info("Valid structure. Optimality not proven.")

    if reference:
        st.write(
            f"Literature reference: {reference} contacts · "
            f"Reference ratio: "
            f"{100 * result.contacts / reference:.2f}%"
        )

    st.write(
        f"**HP sequence:** `{hp}` · "
        f"**Length:** {len(hp)} · "
        f"**Interaction strength:** {strength:g}"
    )

    coords = result.protein.coords

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        *zip(*coords),
        color="gray",
        linewidth=2
    )

    positions = {
        point: i
        for i, point in enumerate(coords)
    }

    # Draw non-bonded H-H contacts.
    for i, (x, y) in enumerate(coords):
        if hp[i] != "H":
            continue

        neighbors = (
            (x + 1, y),
            (x - 1, y),
            (x, y + 1),
            (x, y - 1)
        )

        for q in neighbors:
            j = positions.get(q)

            if j is not None and j > i + 1 and hp[j] == "H":
                ax.plot(
                    [x, q[0]],
                    [y, q[1]],
                    "--",
                    color="green",
                    alpha=0.7
                )

    for residue, color in [
        ("H", "#dc2626"),
        ("P", "#2563eb")
    ]:
        points = [
            p for aa, p in zip(hp, coords)
            if aa == residue
        ]

        if points:
            ax.scatter(
                *zip(*points),
                s=90,
                color=color,
                label=residue,
                zorder=3
            )

    ax.set_aspect("equal")
    ax.set_title(ALGORITHMS[method])
    ax.legend()
    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Red: H · Blue: P · Gray: chain bonds · "
        "Green dashed: non-bonded H-H contacts"
    )

    with st.expander("Protein coordinates"):
        st.dataframe(pd.DataFrame([
            {
                "Index": i + 1,
                "Residue": hp[i],
                "X": x,
                "Y": y
            }
            for i, (x, y) in enumerate(coords)
        ]), hide_index=True)


def show_comparison(results, hp, reference, strength, memory):
    st.header("Live algorithm comparison")

    upper = minwalk_upper_bound(hp)

    rows = []

    for method, result in results.items():
        row = {
            "Algorithm": ALGORITHMS[method],
            "Contacts": result.contacts,
            "Energy": strength * result.energy,
            "Time (s)": result.seconds,
            "Time to best (s)": result.time_to_best_s,
            "Bound ratio (%)": (
                100 * result.contacts / upper
                if upper else 100
            ),
            "Search reduction (%)": result.search_reduction_pct,
            "Valid": is_valid(result.protein),
            "Optimal": result.optimal,
        }

        if method in memory:
            row["Peak Python memory (MiB)"] = memory[method]

        if reference:
            row["Reference ratio (%)"] = (
                100 * result.contacts / reference
            )

        rows.append(row)

    table = pd.DataFrame(rows).set_index("Algorithm")

    st.dataframe(table.round(4))

    charts = [
        ("Solution quality", "Contacts"),
        ("Final energy", "Energy"),
        ("Execution time", "Time (s)"),
        ("Time to best", "Time to best (s)")
    ]

    if memory:
        charts.append(
            ("Memory consumption", "Peak Python memory (MiB)")
        )

    for title, metric in charts:
        st.subheader(title)
        st.bar_chart(table[metric])

    if memory:
        st.caption(
            "Memory is measured in a separate execution using "
            "tracemalloc. Profiling changes search speed and may "
            "change the explored states. Runtime and solution "
            "quality come from the unprofiled execution. "
            "Python allocations are not total process RAM."
        )
    else:
        st.caption("Memory profiling is disabled for this run.")

    # Convergence analysis.
    st.subheader("Energy convergence")

    fig, ax = plt.subplots()

    for method, result in results.items():
        times, contacts = zip(*result.convergence)

        ax.step(
            [*times, result.seconds],
            [-strength * c for c in contacts]
            + [strength * result.energy],
            where="post",
            label=ALGORITHMS[method]
        )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Best energy")
    ax.legend()
    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    # Search statistics.
    st.header("Search statistics")

    stats = pd.DataFrame([
        {
            "Algorithm": ALGORITHMS[method],
            **result.stats
        }
        for method, result in results.items()
    ]).set_index("Algorithm")

    st.dataframe(stats)

    st.subheader("Generated candidates")
    st.bar_chart(stats[["valid", "invalid"]])

    st.subheader("Eliminated constructive states")
    st.bar_chart(
        stats[["pruned", "symmetry", "discarded"]]
    )

    st.subheader("Observed search reduction")

    reduction = table["Search reduction (%)"].dropna()

    if not reduction.empty:
        st.bar_chart(reduction)
    else:
        st.info("No constructive search was required.")

    st.latex(r"R=\frac{P+S+D}{V_s}\times100")

    st.caption(
        "P: pruning events · "
        "S: symmetry eliminations · "
        "D: beam discards · "
        "Vₛ: considered valid constructive states "
        "including roots. "
        "This is an observed search statistic, "
        "not a fraction of the theoretical search space. "
        "REMC attempts are excluded from Vₛ."
    )


def show_benchmark():
    st.header("Benchmark results")

    files = sorted(
        RESULTS.glob("*/detailed.csv")
    )

    if not files:
        st.info(
            "No final benchmark results yet. "
            "Run the benchmark to populate this tab."
        )
        return

    file = st.selectbox(
        "Benchmark configuration",
        files,
        format_func=lambda p: p.parent.name
    )

    data = pd.read_csv(file)

    data = data[
        data["algorithm"].isin(METHODS)
    ].copy()

    if data.empty:
        st.info("No matching benchmark rows.")
        return

    data["algorithm"] = data["algorithm"].map(ALGORITHMS)

    data["bound_ratio"] *= 100
    data["reference_ratio"] *= 100

    st.caption(
        f"{len(data)} recorded executions · "
        f"{data['case'].nunique()} cases · "
        f"{data['seed'].nunique()} distinct seeds. "
        "A running benchmark may be incomplete."
    )

    st.caption(
        "Recorded benchmark energy uses interaction strength = 1."
    )

    metrics = {
        "H-H contacts": "contacts",
        "Energy": "energy",
        "Upper bound ratio (%)": "bound_ratio",
        "Reference ratio (%)": "reference_ratio",
        "Runtime (s)": "runtime_s",
        "Peak process RAM (MiB)": "peak_ram_mib",
        "Time to best (s)": "time_to_best_s",
        "Search reduction (%)": "search_reduction_pct",
        "Explored nodes": "nodes",
        "Generated candidates": "generated",
    }

    cohort = st.selectbox(
        "Dataset",
        sorted(data["cohort"].unique())
    )

    subset = data[
        data["cohort"] == cohort
    ]

    options = [
        label
        for label, column in metrics.items()
        if subset[column].notna().any()
    ]

    metric = st.selectbox(
        "Performance metric",
        options
    )

    summary = subset.groupby(
        "algorithm"
    )[list(metrics.values())].mean()

    st.dataframe(
        summary.rename(
            columns={
                value: key
                for key, value in metrics.items()
            }
        ).round(4)
    )

    st.subheader("Scalability by protein length")

    chart = subset.groupby(
        ["length", "algorithm"]
    )[metrics[metric]].mean().unstack()

    st.line_chart(chart.sort_index())

    st.caption(
        "Values are means across the recorded cases and seeds. "
        "Reference ratio is relative to literature contacts, "
        "not biological accuracy."
    )

    with st.expander("Detailed benchmark data"):
        st.dataframe(subset, hide_index=True)


def show_architecture():
    st.header("Algorithm architecture")

    st.graphviz_chart('''
digraph {
    node [shape=box, style="rounded"];

    Input [label="Protein Sequence"];
    HP [label="HP Model + Upper Bound"];

    Exact [label="Branch and Bound\\nExact"];
    Beam [label="Beam Search\\nHeuristic"];
    Hybrid [label="Hybrid\\nBeam + REMC"];

    Result [label="Result Comparison"];

    Input -> HP;
    HP -> {Exact Beam Hybrid};
    {Exact Beam Hybrid} -> Result;

    {rank=same; Exact; Beam; Hybrid;}
}
''')

    st.subheader("Algorithm overview")

    st.markdown("""
- **Branch and Bound:** Exact DFS with pruning, symmetry reduction and backtracking.
- **Beam Search:** Retains promising partial structures up to the beam width.
- **Hybrid:** Forward/reverse beam restarts and eligible anchored searches use up to 60% of the nominal budget. REMC uses the remaining time unless optimality is already certified. Its 16 replicas use different temperatures, pivot rotations and probabilistic exchanges.
- **MINWALK-inspired upper bound:** A mathematical bound, not a separate folding algorithm.
    """)

    st.subheader("Energy function")

    st.latex(r"E(S)=-\varepsilon C_{HH}(S),\quad\varepsilon>0")

    st.write(
        "Only non-consecutive adjacent H-H pairs count. "
        "Invalid overlapping or disconnected structures "
        "are rejected. Interaction strength scales the reported "
        "energy. The search and REMC temperatures remain in "
        "normalized contact units, so positive interaction "
        "strength does not change the objective ordering."
    )

    st.subheader("Theoretical complexity")

    st.markdown(r"""
| Algorithm | Time | Auxiliary space |
|---|---|---|
| Branch and Bound | $O(3^n)$ | $O(n)$ |
| Beam Search | $O(Bn^2+nB\log B)$ | $O(Bn)$ |
| Hybrid | $O(R(Bn^2+nB\log B)+Tn)$ | $O((B+K)n)$ |
    """)

    st.caption(
        "n: sequence length · "
        "B: maximum beam width · "
        "R: constructive search passes · "
        "T: pivot attempts · "
        "K: replicas (16). "
        "The number of retained seed structures "
        "is bounded by a constant in this implementation. "
        "Assumes average constant-time hash operations; "
        "actual runtime is time-budget limited."
    )


def measure_memory(hp, method, seconds, width, seed):
    tracemalloc.start()

    try:
        solve(hp, method, seconds, width, seed)
        _, peak = tracemalloc.get_traced_memory()
        return peak / 1024**2
    finally:
        tracemalloc.stop()


# APPLICATION

st.set_page_config(
    page_title="Protein Structure Optimization",
    layout="wide"
)

st.title(
    "Protein Structure Prediction and Optimization"
)

st.caption(
    "2D Hydrophobic-Polar Model · Pure Python"
)


with st.sidebar:
    st.header("Input parameters")

    presets = {
        "Custom sequence": (
            "HPHPPHHPHPPHPHHPPHPH",
            None
        )
    }

    presets.update({
        f"{name} ({n} residues)": (seq, ref)
        for name, n, ref, seq in CASES
    })

    preset = st.selectbox(
        "Sequence preset",
        list(presets)
    )

    sequence, reference = presets[preset]

    if preset == "Custom sequence":
        mode = st.radio(
            "Input mode",
            ["hp", "amino"],
            format_func=lambda m: (
                "HP sequence"
                if m == "hp" else "Amino acids"
            )
        )

        sequence = st.text_area(
            "Protein sequence",
            sequence,
            key="custom_sequence"
        )

    else:
        mode = "hp"
        st.code(sequence)

    methods = st.multiselect(
        "Algorithms",
        METHODS,
        default=list(METHODS),
        format_func=ALGORITHMS.get
    )

    seconds = st.number_input(
        "Time budget (seconds)",
        0.1, 60.0, 2.0
    )

    width = st.number_input(
        "Beam width",
        1, 1000, 300
    )

    strength = st.number_input(
        "Interaction strength",
        min_value=0.1,
        max_value=10.0,
        value=1.0,
        step=0.1
    )

    seed = st.number_input(
        "Random seed",
        0, 1000000, 1
    )

    profile_memory = st.checkbox(
        "Measure Python memory",
        value=True
    )

    st.caption(
        "Memory profiling adds a separate execution "
        "per algorithm with the same time budget."
    )

    execute = st.button(
        "Run optimization",
        type="primary"
    )


if execute:
    try:
        hp = to_hp(sequence, mode)

        if not methods:
            raise ValueError(
                "Select at least one algorithm."
            )

        with st.spinner("Optimizing protein structure..."):
            results = {
                method: solve(
                    hp, method, seconds, width, seed
                )
                for method in methods
            }

        memory = {}

        if profile_memory:
            with st.spinner("Measuring memory consumption..."):
                memory = {
                    method: measure_memory(
                        hp, method, seconds, width, seed
                    )
                    for method in methods
                }

        st.session_state["last_run"] = (
            results,
            hp,
            reference,
            seconds,
            width,
            seed,
            strength,
            memory
        )

    except ValueError as error:
        st.error(str(error))


structure, comparison, benchmark, architecture = st.tabs([
    "Protein Structure",
    "Live Comparison",
    "Benchmark Results",
    "Algorithm Architecture"
])

last_run = st.session_state.get("last_run")

if last_run and len(last_run) == 8:
    (
        results,
        hp,
        reference,
        budget,
        beam_width,
        run_seed,
        run_strength,
        memory
    ) = last_run

    with structure:
        st.caption(
            f"Last run: {budget:g} s per algorithm · "
            f"Width {beam_width} · Seed {run_seed} · "
            f"Interaction strength {run_strength:g}"
        )

        show_structure(
            results, hp, reference, run_strength, memory
        )

    with comparison:
        show_comparison(
            results, hp, reference, run_strength, memory
        )

else:
    with structure:
        st.info(
            "Select a sequence and run optimization."
        )

    with comparison:
        st.info(
            "Run optimization to compare algorithms."
        )


with benchmark:
    show_benchmark()

with architecture:
    show_architecture()