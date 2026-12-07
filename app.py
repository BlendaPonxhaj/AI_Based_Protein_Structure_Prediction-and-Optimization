
import tracemalloc

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.algorithms.solver import solve
from src.protein import to_hp, is_valid
from src.minwalk_bound import minwalk_upper_bound
from experiments.benchmark_literature import CASES


ALGORITHMS = {
    "EXACT": "Branch and Bound",
    "BEAM": "Beam Search",
    "HYBRID": "Beam + Local Search"
}

st.set_page_config(
    page_title="Protein Structure Optimization",
    layout="wide"
)

st.title("Protein Structure Prediction and Optimization")
st.caption("2D Hydrophobic-Polar Model")


# INPUT PARAMETERS

with st.sidebar:

    st.header("Input parameters")

    presets = {
        "Custom sequence": "HPHPPHHPHPPHPHHPPHPH",
        **{
            f"{name} ({n} residues)": sequence
            for name, n, reference, sequence in CASES
        }
    }

    preset = st.selectbox(
        "Sequence preset",
        list(presets)
    )

    mode = st.radio(
        "Input mode",
        ["hp", "amino"],
        format_func=lambda m: (
            "HP sequence" if m == "hp"
            else "Amino acids"
        )
    )

    sequence = st.text_area(
        "Protein sequence",
        value=presets[preset],
        key=f"sequence_{preset}"
    )

    methods = st.multiselect(
        "Algorithms",
        list(ALGORITHMS),
        default=list(ALGORITHMS),
        format_func=lambda m: ALGORITHMS[m]
    )

    seconds = st.number_input(
        "Time budget (seconds)",
        min_value=0.1,
        max_value=60.0,
        value=2.0
    )

    width = st.number_input(
        "Beam width",
        min_value=1,
        max_value=1000,
        value=100
    )

    strength = st.number_input(
        "Interaction strength",
        min_value=0.1,
        value=1.0
    )

    seed = st.number_input(
        "Random seed",
        min_value=0,
        value=42
    )

    execute = st.button(
        "Run optimization",
        type="primary",
        width="stretch"
    )


# EXECUTION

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
                        hp,
                        algorithm=method,
                        seconds=seconds,
                        beam_width=width,
                        seed=seed
                    )

                    _, peak = tracemalloc.get_traced_memory()

                finally:
                    tracemalloc.stop()

                results[method] = (
                    result,
                    peak / 1024**2
                )

        st.session_state["results"] = results
        st.session_state["hp"] = hp
        st.session_state["strength"] = strength

    except ValueError as error:
        st.error(str(error))


if "results" not in st.session_state:
    st.info("Select a sequence and run the optimization.")
    st.stop()


results = st.session_state["results"]
hp = st.session_state["hp"]
strength = st.session_state["strength"]

upper = minwalk_upper_bound(hp)

structure, comparison, architecture = st.tabs([
    "Protein Structure",
    "Experimental Results",
    "Algorithm Architecture"
])


# STRUCTURE VISUALIZATION

with structure:

    method = st.selectbox(
        "Displayed algorithm",
        list(results),
        format_func=lambda m: ALGORITHMS[m]
    )

    result, peak = results[method]

    columns = st.columns(4)

    columns[0].metric(
        "Energy",
        f"{-strength * result.contacts:g}"
    )

    columns[1].metric(
        "H-H contacts",
        result.contacts
    )

    columns[2].metric(
        "Upper bound",
        result.certified_upper
    )

    columns[3].metric(
        "Runtime",
        f"{result.seconds:.4f} s"
    )

    if result.optimal:
        st.success("Optimal solution certified.")
    else:
        st.info("Valid solution. Optimality not yet proven.")

    st.write(f"**HP sequence:** `{hp}`")

    coords = result.protein.coords
    x, y = zip(*coords)

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(x, y, color="gray", linewidth=2)

    # Non-consecutive hydrophobic contacts.

    for i, a in enumerate(coords):

        for j in range(i + 2, len(coords)):

            b = coords[j]

            if (
                hp[i] == hp[j] == "H"
                and abs(a[0] - b[0])
                + abs(a[1] - b[1]) == 1
            ):

                ax.plot(
                    [a[0], b[0]],
                    [a[1], b[1]],
                    linestyle="--",
                    color="green",
                    alpha=0.7
                )

    for residue, color in [
        ("H", "#dc2626"),
        ("P", "#2563eb")
    ]:

        points = [
            p for i, p in enumerate(coords)
            if hp[i] == residue
        ]

        if points:
            px, py = zip(*points)

            ax.scatter(
                px, py,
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

    with st.expander("Protein coordinates"):

        st.dataframe(pd.DataFrame([
            {
                "Index": i + 1,
                "Residue": hp[i],
                "X": px,
                "Y": py
            }
            for i, (px, py) in enumerate(coords)
        ]))


# ALGORITHM COMPARISON

with comparison:

    rows = []

    for method, (result, peak) in results.items():

        rows.append({
            "Algorithm": ALGORITHMS[method],
            "Contacts": result.contacts,
            "Energy": -strength * result.contacts,
            "Time (s)": round(result.seconds, 4),
            "Python memory (MiB)": round(peak, 3),
            "Upper bound ratio (%)": round(
                100 * result.contacts / upper
                if upper else 100, 2
            ),
            "Valid": is_valid(result.protein),
            "Optimal": result.optimal
        })

    table = pd.DataFrame(rows)

    st.dataframe(
        table,
        hide_index=True,
        width="stretch"
    )

    st.subheader("Solution quality")

    st.bar_chart(
        table.set_index("Algorithm")["Contacts"]
    )

    st.subheader("Execution time")

    st.bar_chart(
        table.set_index("Algorithm")["Time (s)"]
    )

    st.subheader("Memory consumption")

    st.bar_chart(
        table.set_index("Algorithm")["Python memory (MiB)"]
    )

    st.caption(
        "Memory represents peak traced Python allocations, "
        "not total process RAM. Memory tracing affects runtime."
    )

    st.subheader("Convergence")

    fig, ax = plt.subplots()

    for method, (result, peak) in results.items():

        times, contacts = zip(*result.convergence)

        times = list(times) + [result.seconds]
        values = [
            -strength * c for c in contacts
        ] + [-strength * result.contacts]

        ax.step(
            times,
            values,
            where="post",
            label=ALGORITHMS[method]
        )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Best energy")
    ax.legend()
    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)


# SEARCH STATISTICS

with comparison:

    st.divider()
    st.header("Search Statistics")

    rows = []

    for method, (result, peak) in results.items():

        rows.append({
            "Algorithm": ALGORITHMS[method],
            **result.stats
        })

    table = pd.DataFrame(rows)

    st.dataframe(
        table,
        hide_index=True,
        width="stretch"
    )

    st.subheader("Generated candidates")

    st.bar_chart(
        table.set_index("Algorithm")[
            ["valid", "invalid", "no_op"]
        ]
    )

    st.subheader("Search-space reduction")

    st.bar_chart(
        table.set_index("Algorithm")[
            ["symmetry", "pruned", "discarded"]
        ]
    )

    st.caption(
        "Pruned: bound or trapped-chain elimination. "
        "Discarded: candidates removed by beam-width limits. "
        "Valid candidates may represent incomplete structures."
    )


# ALGORITHM ARCHITECTURE

with architecture:

    st.subheader("Algorithm Architecture")

    st.graphviz_chart("""
    digraph Architecture {

        graph [rankdir=TB, bgcolor="transparent",
               nodesep=0.5, ranksep=0.5];

        node [shape=box, style="rounded,filled",
              fillcolor="#1e293b", fontcolor="white",
              color="#64748b", fontname="Arial"];

        edge [color="#94a3b8"];

        Input [label="Protein Sequence"];

        HP [label="HP Model"];

        Bounds [label="Calculate Upper Bound"];

        Select [label="Select Algorithm", shape=diamond];

        Exact [label="Branch and Bound"];

        Beam [label="Beam Search"];

        Hybrid [label="Hybrid Algorithm"];

        DFS [label="DFS + Backtracking"];

        Pruning [label="Pruning + Symmetry Reduction"];

        Candidates [label="Generate Candidate Structures"];

        Ranking [label="Rank and Keep Top Candidates"];

        Initial [label="Beam Search"];

        Local [label="Local Search"];

        Moves [label="Pivot and Corner Flip"];

        Best [label="Best Valid Structure",
              fillcolor="#065f46"];

        Output [label="Energy, Runtime, Memory and Statistics"];

        Input -> HP -> Bounds -> Select;

        Select -> Exact;
        Select -> Beam;
        Select -> Hybrid;

        Exact -> DFS -> Pruning -> Best;

        Beam -> Candidates -> Ranking -> Best;

        Hybrid -> Initial -> Local -> Moves -> Best;

        Best -> Output;
    }
    """)

    st.subheader("Algorithm Overview")

    with st.expander("Branch and Bound"):
        st.write(
            "Explores protein conformations using depth-first "
            "search and backtracking. Upper bounds and symmetry "
            "reduction eliminate unnecessary search branches."
        )

    with st.expander("Beam Search"):
        st.write(
            "Builds protein conformations incrementally and "
            "retains only the best candidates at each level, "
            "according to the beam width."
        )

    with st.expander("Hybrid Algorithm"):
        st.write(
            "Combines Beam Search with Local Search. "
            "Pivot and corner flip transformations attempt "
            "to improve the initial structure."
        )

    st.subheader("Optimization Techniques")

    st.markdown("""
    - **MINWALK Bound:** Limits the maximum possible H-H contacts.
    - **Parity Bound:** Restricts contacts using lattice parity.
    - **Symmetry Reduction:** Avoids equivalent conformations.
    - **Pruning:** Eliminates unpromising search branches.
    - **Beam Width:** Limits the number of retained candidates.
    - **Local Search:** Improves existing conformations.
    """)

    st.caption(
        "The objective is to maximize non-consecutive H-H "
        "contacts and minimize the energy of a valid 2D structure."
    )
