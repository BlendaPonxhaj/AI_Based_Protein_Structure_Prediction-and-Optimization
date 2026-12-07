
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from experiments.benchmark_literature import CASES
from src.algorithms.solver import solve
from src.minwalk_bound import minwalk_upper_bound
from src.protein import is_valid, to_hp

ALGORITHMS = {
    "EXACT": "Branch and Bound",
    "BEAM": "Beam Search",
    "HYBRID": "Beam + Local Search",
}

BENCHMARK = Path(__file__).resolve().parent / "results/python_simplified/2s_3seeds_w100/by_length.csv"


def show_structure(results, hp, strength):
    method = st.selectbox(
        "Displayed algorithm", list(results),
        format_func=ALGORITHMS.get
    )
    result, _ = results[method]

    metrics = {
        "Energy": f"{-strength * result.contacts:g}",
        "H-H contacts": result.contacts,
        "Certified upper bound": result.certified_upper,
        "Runtime": f"{result.seconds:.4f} s",
    }

    for column, (label, value) in zip(st.columns(4), metrics.items()):
        column.metric(label, value)

    if result.optimal:
        st.success("Optimal solution certified.")
    else:
        st.info("Valid solution. Optimality not yet proven.")

    st.write(f"**HP sequence:** `{hp}`")
    st.write(f"**Protein length:** {len(hp)} residues")

    coords = result.protein.coords
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(*zip(*coords), color="gray", linewidth=2)

    for i, a in enumerate(coords):
        for j in range(i + 2, len(coords)):
            b = coords[j]
            if hp[i] == hp[j] == "H" and abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
                ax.plot(
                    [a[0], b[0]], [a[1], b[1]],
                    "--", color="green", alpha=0.7
                )

    for residue, color in [("H", "#dc2626"), ("P", "#2563eb")]:
        points = [p for aa, p in zip(hp, coords) if aa == residue]
        if points:
            ax.scatter(*zip(*points), s=90, color=color, label=residue, zorder=3)

    ax.set_aspect("equal")
    ax.set_title(ALGORITHMS[method])
    ax.legend()
    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Protein coordinates"):
        st.dataframe(pd.DataFrame([
            {"Index": i + 1, "Residue": hp[i], "X": x, "Y": y}
            for i, (x, y) in enumerate(coords)
        ]), hide_index=True)


def show_comparison(results, hp, strength):
    st.header("Algorithm Comparison")

    upper = minwalk_upper_bound(hp)
    rows = []

    for method, (result, peak) in results.items():
        rows.append({
            "Algorithm": ALGORITHMS[method],
            "Contacts": result.contacts,
            "Energy": -strength * result.contacts,
            "Time (s)": result.seconds,
            "Time to best (s)": result.time_to_best_s,
            "Python memory (MiB)": peak,
            "Upper bound ratio (%)": 100 * result.contacts / upper if upper else 100,
            "Search reduction (%)": result.search_reduction_pct,
            "Valid": is_valid(result.protein),
            "Optimal": result.optimal,
        })

    table = pd.DataFrame(rows).set_index("Algorithm")
    st.dataframe(table.round(4), width="stretch")

    st.caption(
        "Upper bound ratio measures contact quality relative "
        "to a mathematical bound, not biological accuracy."
    )

    for title, metric in [
        ("Solution quality", "Contacts"),
        ("Execution time", "Time (s)"),
        ("Memory consumption", "Python memory (MiB)"),
        ("Convergence speed", "Time to best (s)"),
    ]:
        st.subheader(title)
        st.bar_chart(table[metric])

    st.caption(
        "Live memory is peak traced Python allocations, "
        "not process RAM. Tracing affects runtime. "
        "Time to best records the first achievement "
        "of the final best score."
    )

    st.subheader("Convergence")
    fig, ax = plt.subplots()

    for method, (result, _) in results.items():
        times, contacts = zip(*result.convergence)

        ax.step(
            list(times) + [result.seconds],
            [-strength * c for c in contacts] + [-strength * result.contacts],
            where="post",
            label=ALGORITHMS[method]
        )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Best energy")
    ax.legend()
    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.header("Search Statistics")

    stats = pd.DataFrame([
        {"Algorithm": ALGORITHMS[method], **result.stats}
        for method, (result, _) in results.items()
    ]).set_index("Algorithm")

    st.dataframe(stats, width="stretch")

    st.subheader("Generated candidates")
    st.bar_chart(stats[["valid", "invalid"]])

    st.subheader("Eliminated constructive states")
    st.bar_chart(stats[["pruned", "symmetry", "discarded"]])

    st.caption(
        "Valid candidates may be partial structures. "
        "For Hybrid, nodes count Beam Search states "
        "and local_attempts counts local moves."
    )

    st.subheader("Observed Search Space Reduction (%)")

    reduction = table["Search reduction (%)"].dropna()

    if reduction.empty:
        st.info("No constructive search was required.")
    else:
        fig, ax = plt.subplots(figsize=(8, 4))

        bars = ax.bar(
            reduction.index, reduction,
            color="#60a5fa", width=0.5
        )

        ax.bar_label(bars, fmt="%.2f%%", padding=5)
        ax.set_ylabel("Search reduction (%)")
        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.latex(r"R=\frac{P+S+D}{V_s}\times100")

    st.markdown(
        "**P:** Bound or trapped-chain pruning · "
        "**S:** Symmetry eliminations · "
        "**D:** Beam discards · "
        "**Vₛ:** Valid constructive states, including the root."
    )

    st.caption(
        "This is the proportion of considered valid constructive "
        "states eliminated, not the fraction of the entire "
        "theoretical search space. Local search attempts are excluded."
    )


def show_scalability():
    st.divider()
    st.header("Scalability Analysis")

    if not BENCHMARK.exists():
        st.info("Run the benchmark to view scalability results.")
        return

    data = pd.read_csv(BENCHMARK)
    data = data[data["cohort"] == "synthetic"].copy()
    data["algorithm"] = data["algorithm"].map(ALGORITHMS)
    data["bound_ratio"] *= 100

    metrics = {
        "Upper bound ratio (%)": "bound_ratio",
        "H-H contacts": "contacts",
        "Execution time (s)": "runtime_s",
        "Peak RAM (MiB)": "peak_ram_mib",
        "Time to best (s)": "time_to_best_s",
        "Search reduction (%)": "search_reduction_pct",
        "Explored nodes": "nodes",
        "Generated candidates": "generated",
        "Pruned states": "pruned",
        "Discarded candidates": "discarded",
    }

    selected = st.selectbox("Performance metric", list(metrics))

    chart = data.pivot(
        index="length",
        columns="algorithm",
        values=metrics[selected]
    ).sort_index()

    st.line_chart(chart)

    st.caption(
        "Precomputed benchmark: 18 synthetic sequences, "
        "3 seeds, 2-second budget, beam width 100. "
        "Memory is peak process RAM; energy uses interaction strength 1."
    )

    with st.expander("Benchmark data"):
        st.dataframe(chart.round(4), width="stretch")


def show_architecture():
    st.header("Algorithm Architecture")

    st.graphviz_chart('''
    digraph Architecture {
        node [shape=box, style="rounded,filled",
              fillcolor="#1e293b", fontcolor="white"];

        Input [label="Protein Sequence"];
        HP [label="HP Model"];
        Bounds [label="Calculate Upper Bound"];
        Select [label="Select Algorithm", shape=diamond];

        Exact [label="Branch and Bound"];
        Beam [label="Beam Search"];
        Hybrid [label="Hybrid"];

        DFS [label="DFS + Backtracking + Pruning"];
        Ranking [label="Generate and Rank Candidates"];
        Local [label="Beam Search + Pivot Rotation"];

        Best [label="Best Valid Structure", fillcolor="#065f46"];
        Output [label="Energy, Runtime, Memory and Statistics"];

        Input -> HP -> Bounds -> Select;
        Select -> Exact -> DFS -> Best;
        Select -> Beam -> Ranking -> Best;
        Select -> Hybrid -> Local -> Best;
        Best -> Output;
    }
    ''')

    st.subheader("Algorithm Overview")

    st.markdown("""
- **Branch and Bound:** DFS and backtracking with safe pruning. Optimality is certified after complete search or reaching the global upper bound.
- **Beam Search:** Builds conformations incrementally, retaining at most B states per level ranked by current H-H contacts.
- **Hybrid:** Runs Beam Search, then uses the remaining budget for pivot moves. Valid moves with equal or better energy are accepted.
    """)

    st.subheader("Energy Function")
    st.latex(r"E(S)=-\varepsilon C_{HH}(S)")

    st.write(
        "S is the structure, ε is positive interaction strength, "
        "and Cₕₕ counts non-consecutive adjacent H-H pairs. "
        "Maximizing contacts minimizes energy. "
        "Overlaps and disconnected chains are invalid."
    )

    st.caption(
        "Positive interaction strength scales the displayed energy "
        "without changing the optimization objective."
    )

    st.subheader("Optimization Techniques")

    st.markdown("""
- **Hash sets and maps:** Fast collision checks and linear-time energy evaluation.
- **Incremental contacts:** Constant-time scoring of one extension.
- **MINWALK-inspired and parity bounds:** Global upper bound, parity-based branch pruning and early termination.
- **Symmetry reduction and backtracking:** Avoid equivalent folds and reuse the current path.
- **Branch ordering and beam width:** Prioritize promising moves and limit retained states.
- **Pivot rotation:** Local improvement while preserving chain connectivity.
    """)

    st.divider()
    st.header("Theoretical Complexity Analysis")

    st.write("n: sequence length · B: beam width · T: local search attempts")

    st.markdown(r"""
| Algorithm | Time | Space |
|---|---|---|
| Branch and Bound | $O(3^n)$ | $O(n)$ |
| Beam Search | $O(Bn^2+nB\log B)$ | $O(Bn)$ |
| Hybrid | $O(Bn^2+nB\log B+Tn)$ | $O(Bn)$ |
    """)

    with st.expander("Complexity derivation"):
        st.markdown(r"""
**Branch and Bound:** After fixing two residues, there are at most three extensions per level. The geometric sum is $O(3^n)$. Pruning reduces actual work, but the upper bound remains exponential. DFS stores only the current path, sets, recursion stack and best structure: $O(n)$ space.

**Beam Search:** Each of $O(n)$ levels copies and checks at most $O(B)$ states of size $O(n)$ and sorts $O(B)$ candidates. This gives $O(Bn^2+nB\log B)$ time and $O(Bn)$ space.

**Hybrid:** Each pivot, validity check and energy evaluation takes $O(n)$ time. T attempts add $O(Tn)$ time and $O(n)$ space; Beam Search dominates peak space.
        """)

    with st.expander("Supporting Functions"):
        st.markdown(r"""
| Function | Time | Auxiliary Space |
|---|---|---|
| HP conversion | $O(n)$ | $O(n)$ |
| Validation | $O(n)$ | $O(n)$ |
| Energy | $O(n)$ | $O(n)$ |
| Parity upper bound | $O(n)$ | $O(1)$ |
| MINWALK-inspired upper bound | $O(n)$ | $O(1)$ |
| Neighbor generation | $O(1)$ | $O(1)$ |
| Incremental contacts | $O(1)$ | $O(1)$ |
        """)

    st.caption(
        "These bounds describe the solver, assuming average O(1) "
        "hash operations. Actual runtime depends on the sequence, "
        "pruning and time budget."
    )


# APPLICATION

st.set_page_config(
    page_title="Protein Structure Optimization",
    layout="wide"
)

st.title("Protein Structure Prediction and Optimization")
st.caption("2D Hydrophobic-Polar Model")

with st.sidebar:
    st.header("Input parameters")

    presets = {
        "Custom sequence": "HPHPPHHPHPPHPHHPPHPH",
        **{
            f"{name} ({n} residues)": sequence
            for name, n, _, sequence in CASES
        }
    }

    preset = st.selectbox("Sequence preset", list(presets))

    if preset == "Custom sequence":
        mode = st.radio(
            "Input mode", ["hp", "amino"],
            format_func=lambda m: "HP sequence" if m == "hp" else "Amino acids"
        )
        sequence = st.text_area(
            "Protein sequence", presets[preset],
            key="custom_sequence"
        )
    else:
        mode = "hp"
        sequence = presets[preset]
        st.text_area(
            "Protein sequence (HP)", sequence,
            key=f"preset_{preset}", disabled=True
        )

    st.caption(f"Protein length: {len(''.join(sequence.split()))} residues")

    methods = st.multiselect(
        "Algorithms", list(ALGORITHMS),
        default=list(ALGORITHMS),
        format_func=ALGORITHMS.get
    )

    seconds = st.number_input("Time budget (seconds)", 0.1, 60.0, 2.0)
    width = st.number_input("Beam width", 1, 1000, 100)
    strength = st.number_input("Interaction strength", min_value=0.1, value=1.0)

    execute = st.button(
        "Run optimization", type="primary", width="stretch"
    )

if execute:
    try:
        hp = to_hp(sequence, mode)

        if not methods:
            raise ValueError("Select at least one algorithm.")

        results = {}

        with st.spinner("Optimizing protein structure..."):
            for method in methods:
                tracemalloc.start()

                try:
                    result = solve(
                        hp, algorithm=method,
                        seconds=seconds, beam_width=width
                    )
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()

                results[method] = (result, peak / 1024**2)

        st.session_state["last_run"] = (
            results, hp, strength, seconds, width
        )

    except ValueError as error:
        st.error(str(error))

structure, comparison, architecture = st.tabs([
    "Protein Structure",
    "Experimental Results",
    "Algorithm Architecture"
])

last_run = st.session_state.get("last_run")

if last_run:
    results, hp, strength, budget, beam_width = last_run

    with structure:
        st.caption(
            f"Last run: {budget:g} s budget per algorithm "
            f"· Beam width {beam_width}"
        )
        show_structure(results, hp, strength)

    with comparison:
        show_comparison(results, hp, strength)
else:
    with structure:
        st.info("Select a sequence and run the optimization.")

    with comparison:
        st.info("Run optimization to compare live results.")

with comparison:
    show_scalability()

with architecture:
    show_architecture()
