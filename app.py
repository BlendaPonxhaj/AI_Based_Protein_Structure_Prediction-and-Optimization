
import io
import json

from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from src.algorithms.ahpfo import run, normalize
from experiments.benchmark_literature import CASES


st.set_page_config(
    page_title="AHPFO | Protein Optimization",
    page_icon="🧬",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 4.5rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    background: rgba(128,128,128,.06);
    border: 1px solid rgba(128,128,128,.18);
    padding: 14px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {
    font-size: 28px;
}
textarea {
    font-family: monospace !important;
}
</style>
""", unsafe_allow_html=True)


ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results" / "optimized"

ALGORITHMS = {
    "AHPFO_MW_CORE": "AHPFO Optimized",
    "BEAM": "Sparse Beam Search",
    "EXACT": "Branch and Bound",
    "REMC": "Replica Exchange Monte Carlo"
}

PRESETS = {
    f"{name} — {n} residues": seq
    for name, n, ref, seq in CASES
}

REFERENCES = {
    seq: (name, ref)
    for name, n, ref, seq in CASES
}


def metrics(items):

    columns = st.columns(len(items))

    for column, (label, value) in zip(columns, items):
        column.metric(label, value)


def number(value):
    return f"{value:,}"


def ram_text(value):
    return (
        f"{value:.2f} MiB"
        if value is not None else "N/A"
    )


def plot_structure(result, contacts=True, indices=False):

    protein = result.protein
    coords = protein.coords
    seq = protein.sequence

    fig, ax = plt.subplots(
        figsize=(6, 5.5),
        facecolor="#111827"
    )

    ax.set_facecolor("#111827")

    xs, ys = zip(*coords)

    ax.plot(
        xs, ys,
        color="#94a3b8",
        linewidth=2,
        zorder=1
    )

    if contacts:

        for i in range(len(seq)):

            for j in range(i + 2, len(seq)):

                if seq[i] != "H" or seq[j] != "H":
                    continue

                x1, y1 = coords[i]
                x2, y2 = coords[j]

                if abs(x1-x2) + abs(y1-y2) == 1:

                    ax.plot(
                        [x1, x2],
                        [y1, y2],
                        color="#f87171",
                        linestyle="--",
                        linewidth=1.8,
                        zorder=2
                    )

    span = max(
        max(xs) - min(xs),
        max(ys) - min(ys),
        1
    )

    size = min(300, 22000 / (span + 2)**2)
    font = max(4, min(9, 85 / (span + 2)))

    for i, ((x, y), residue) in enumerate(
        zip(coords, seq)
    ):

        color = (
            "#3b82f6"
            if residue == "H"
            else "#f59e0b"
        )

        ax.scatter(
            x, y,
            s=size,
            color=color,
            edgecolors="white",
            linewidths=.7,
            zorder=3
        )

        label = (
            str(i+1) if indices
            else result.input_sequence[i]
        )

        ax.text(
            x, y, label,
            color="white",
            ha="center",
            va="center",
            fontsize=font,
            weight="bold",
            zorder=4
        )

    legend = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            color="#3b82f6",
            label="Hydrophobic"
        ),
        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            color="#f59e0b",
            label="Polar"
        ),
        Line2D(
            [0], [0],
            color="#94a3b8",
            label="Backbone"
        )
    ]

    if contacts:

        legend.append(
            Line2D(
                [0], [0],
                color="#f87171",
                linestyle="--",
                label="H-H contact"
            )
        )

    ax.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(.5, -.07),
        ncol=2,
        facecolor="#1f2937",
        labelcolor="white",
        fontsize=8
    )

    ax.set_aspect("equal")

    ax.xaxis.set_major_locator(
        MaxNLocator(integer=True)
    )

    ax.yaxis.set_major_locator(
        MaxNLocator(integer=True)
    )

    ax.tick_params(colors="#94a3b8")

    for spine in ax.spines.values():
        spine.set_color("#374151")

    ax.grid(
        color="#64748b",
        alpha=.15
    )

    ax.set_axisbelow(True)
    ax.margins(.12)

    ax.set_title(
        "Optimized protein conformation",
        color="white"
    )

    fig.tight_layout()

    return fig


# HEADER

st.caption(
    "COMPUTATIONAL BIOLOGY / ALGORITHM ENGINEERING"
)

st.title("🧬 Protein Structure Optimization")

st.write(
    "Adaptive Hybrid Protein Folding Optimization"
)

st.divider()


# CONFIGURATION

with st.sidebar:

    st.header("Configuration")

    mode = st.radio(
        "Input representation",
        ["hp", "amino"],
        format_func=lambda x: (
            "HP model" if x == "hp"
            else "Amino acid sequence"
        )
    )

    if mode == "hp":

        options = list(PRESETS) + ["Custom sequence"]

        selected = st.selectbox(
            "Benchmark sequence",
            options,
            index=7
        )

        default = PRESETS.get(selected, "")

    else:

        selected = "Amino acids"
        default = "ACDEFGHIKLMNPQRSTVWY"

    with st.form("optimization"):

        sequence = st.text_area(
            "Protein sequence",
            value=default,
            key=f"input_{mode}_{selected}",
            height=130
        )

        expected_length = st.number_input(
            "Protein length (0 = automatic)",
            min_value=0,
            max_value=200,
            value=0
        )

        algorithm = st.selectbox(
            "Optimization algorithm",
            list(ALGORITHMS),
            format_func=ALGORITHMS.get
        )

        strength = st.number_input(
            "H-H interaction strength",
            min_value=.1,
            max_value=10.0,
            value=1.0,
            step=.1
        )

        seconds = st.slider(
            "Time budget (seconds)",
            .5, 10.0, 2.0, .5
        )

        width = st.number_input(
            "Beam width",
            50, 2000, 300, 50,
            help="Used by Beam and AHPFO."
        )

        seed = st.number_input(
            "Random seed",
            0, 2147483647, 5002
        )

        submitted = st.form_submit_button(
            "Optimize protein",
            type="primary",
            width="stretch"
        )

    st.divider()

    show_contacts = st.checkbox(
        "Show H-H contacts",
        value=True
    )

    show_indices = st.checkbox(
        "Show residue indices",
        value=False
    )

    st.caption("2D Square Lattice HP Model")
    st.caption("Native C++17 optimization engine")


# SOLVE

if submitted:

    st.session_state.pop("profiled_result", None)

    try:

        if (
            expected_length
            and len(normalize(sequence))
            != expected_length
        ):
            raise ValueError(
                "Protein length does not match the sequence."
            )

        with st.spinner("Optimizing protein structure..."):

            result = run(
                sequence=sequence,
                seed=int(seed),
                beam_width=int(width),
                seconds=float(seconds),
                input_mode=mode,
                interaction_strength=float(strength),
                algorithm=algorithm
            )

        st.session_state["profiled_result"] = result

        st.session_state["profiled_params"] = {
            "seed": int(seed),
            "beam_width": int(width),
            "time_budget": float(seconds),
            "interaction_strength": float(strength)
        }

    except Exception as exc:
        st.error(str(exc))


result = st.session_state.get("profiled_result")

optimization, statistics, convergence, benchmark, architecture = (
    st.tabs([
        "Optimization",
        "Search Statistics",
        "Convergence",
        "Benchmark Results",
        "Algorithm Architecture"
    ])
)


# OPTIMIZATION TAB

with optimization:

    if result is None:

        st.info(
            "Select an algorithm and optimize a protein."
        )

    else:

        seq = result.protein.sequence
        params = st.session_state["profiled_params"]

        reference_case = REFERENCES.get(seq)

        st.subheader(ALGORITHMS[result.algorithm])

        if result.optimal:

            st.success(
                "Global optimality mathematically certified."
            )

        elif (
            reference_case
            and result.contacts >= reference_case[1]
        ):

            st.success(
                "Literature reference reached. "
                "Global optimality is not yet proven."
            )

        else:

            st.info(
                "Valid structure found. "
                "Global optimality is not yet proven."
            )

        metrics([
            ("Protein length", len(seq)),
            ("Energy", f"{result.energy:g}"),
            ("H-H contacts", result.contacts),
            ("Execution time", f"{result.wall_seconds:.4f} s")
        ])

        metrics([
            ("Parity UB", result.upper_bound),
            ("Certified UB", result.certified_upper),
            ("Certified gap", result.certified_gap),
            ("UB ratio", f"{result.ratio:.2f}%")
        ])

        st.progress(result.ratio / 100)

        st.caption(
            "Ratio relative to the original parity bound, "
            "not necessarily the true optimum."
        )

        metrics([
            ("Peak native RAM", ram_text(result.peak_ram_mib)),
            ("Time to best", f"{result.time_to_best:.4f} s"),
            ("Validity", "Valid"),
            ("Solver status", result.status)
        ])

        if result.wall_seconds > params["time_budget"]:

            st.warning(
                "The observed execution time exceeded "
                "the requested budget."
            )

        if reference_case:

            name, ref = reference_case

            metrics([
                ("Reference case", name),
                ("Reference contacts", ref),
                ("Reference ratio",
                 f"{100 * result.contacts / ref:.2f}%"),
                ("Reference gap", ref - result.contacts)
            ])

        st.divider()

        left, right = st.columns([1.5, 1])

        with left:

            fig = plot_structure(
                result,
                show_contacts,
                show_indices
            )

            st.pyplot(fig, width="content")

            image = io.BytesIO()

            fig.savefig(
                image,
                format="png",
                dpi=250,
                bbox_inches="tight",
                facecolor=fig.get_facecolor()
            )

            plt.close(fig)

            st.download_button(
                "Download structure (PNG)",
                image.getvalue(),
                "protein_structure.png",
                "image/png"
            )

        with right:

            st.subheader("Structure details")

            metrics([
                ("Hydrophobic", seq.count("H")),
                ("Polar", seq.count("P"))
            ])

            st.write("**Original sequence**")
            st.code(
                result.input_sequence,
                language=None
            )

            st.write("**HP representation**")
            st.code(seq, language=None)

            st.write(
                "**Interaction strength:**",
                result.interaction_strength
            )

            st.write(
                "**Native execution time:**",
                f"{result.native_seconds:.4f} s"
            )

            st.write("**Parameters:**", params)

            coordinates = [
                {
                    "Index": i+1,
                    "Residue": result.input_sequence[i],
                    "HP": seq[i],
                    "X": x,
                    "Y": y
                }
                for i, (x, y)
                in enumerate(result.protein.coords)
            ]

            with st.expander("Protein coordinates"):

                st.dataframe(
                    pd.DataFrame(coordinates),
                    hide_index=True,
                    width="stretch"
                )

            export = {
                "algorithm": result.algorithm,
                "input_sequence": result.input_sequence,
                "input_mode": result.input_mode,
                "hp_sequence": seq,
                "length": len(seq),
                "energy": result.energy,
                "contacts": result.contacts,
                "upper_bound": result.upper_bound,
                "certified_upper": result.certified_upper,
                "status": result.status,
                "execution_time": result.wall_seconds,
                "peak_ram_mib": result.peak_ram_mib,
                "parameters": params,
                "coordinates": coordinates,
                "sparse_stats": result.beam_stats,
                "anchor_stats": result.anchor_stats,
                "exact_stats": result.exact_stats,
                "remc_stats": result.remc_stats,
                "convergence": result.convergence
            }

            st.download_button(
                "Export complete results (JSON)",
                json.dumps(export, indent=4),
                "protein_results.json",
                "application/json"
            )


# SEARCH STATISTICS TAB

with statistics:

    st.subheader("Search-space analysis")

    if result is None:

        st.info("Run an optimization first.")

    else:

        b = result.beam_stats
        a = result.anchor_stats
        e = result.exact_stats
        m = result.remc_stats

        metrics([
            ("Beam candidates",
             number(b["generated"] + a["generated"])),
            ("Exact DFS nodes",
             number(e["nodes"])),
            ("REMC attempts",
             number(m["attempts"]))
        ])

        st.subheader("Beam Search statistics")

        beam_rows = []

        for label, data in [
            ("Sparse Beam", b),
            ("Anchored Beam", a)
        ]:

            beam_rows.append({
                "Phase": label,
                "Generated": data["generated"],
                "Non-overlapping": data["valid"],
                "Overlapping": data["overlap"],
                "Pruned": data["pruned"],
                "Pruning (%)": round(
                    data["pruning_pct"], 2
                ),
                "Complete folds": data["complete"]
            })

        st.dataframe(
            pd.DataFrame(beam_rows),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "Non-overlapping candidates may still be "
            "incomplete or rejected by other constraints."
        )

        if b["generated"] or a["generated"]:

            pruning = pd.DataFrame({
                "Sparse Beam": [
                    b["symmetry"],
                    b["trapped"],
                    b["bounded"],
                    b["beam_pruned"],
                    0, 0
                ],
                "Anchored Beam": [
                    a["symmetry"],
                    a["trapped"],
                    a["bounded"],
                    a["beam_pruned"],
                    a["closure"],
                    a["domain"]
                ]
            }, index=[
                "Symmetry",
                "Trapped",
                "Upper bound",
                "Beam width",
                "Closure",
                "Domain"
            ])

            st.bar_chart(pruning)

        st.caption(
            "Pruning percentage is measured among "
            "generated non-overlapping candidates, "
            "not the entire theoretical search space."
        )

        st.divider()

        st.subheader("Exact DFS statistics")

        metrics([
            ("Visited nodes", number(e["nodes"])),
            ("Bound-pruned nodes", number(e["bounded"])),
            ("Bound pruning",
             f"{e['bound_pruning_pct']:.2f}%")
        ])

        metrics([
            ("Generated", number(e["generated"])),
            ("Non-overlapping", number(e["valid"])),
            ("Overlapping", number(e["overlap"])),
            ("Complete folds", number(e["complete"]))
        ])

        st.divider()

        st.subheader("Replica Exchange statistics")

        metrics([
            ("Attempted moves", number(m["attempts"])),
            ("Valid moves", number(m["valid_moves"])),
            ("Accepted moves", number(m["accepted_moves"])),
            ("Exchanges", number(m["exchanges"]))
        ])

        metrics([
            ("Unavailable moves", number(m["unavailable"])),
            ("Invalid moves", number(m["invalid_moves"])),
            ("Acceptance ratio",
             f"{m['acceptance_pct']:.2f}%")
        ])

        st.caption(
            "Beam candidates, DFS nodes and REMC moves "
            "are different units of search effort."
        )


# CONVERGENCE TAB

with convergence:

    st.subheader("Measured convergence")

    if result is None:

        st.info("Run an optimization first.")

    else:

        history = pd.DataFrame(result.convergence)

        metrics([
            ("Best energy", f"{result.energy:g}"),
            ("Time to best", f"{result.time_to_best:.6f} s"),
            ("Recorded improvements",
             len(history[history["phase"].isin([
                 "SPARSE", "EXACT", "ANCHORED", "REMC"
             ])]))
        ])

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.step(
            history["seconds"],
            history["energy"],
            where="post",
            color="#2563eb",
            linewidth=2
        )

        ax.set_xlabel("Native execution time (s)")
        ax.set_ylabel("Best energy")
        ax.set_title(ALGORITHMS[result.algorithm])
        ax.grid(alpha=.2)

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            history,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "Download convergence data (CSV)",
            history.to_csv(index=False),
            "convergence.csv",
            "text/csv"
        )



# BENCHMARK RESULTS TAB

with benchmark:

    st.subheader("Final experimental evaluation")

    dataset = st.radio(
        "Dataset",
        ["Literature", "Synthetic"],
        horizontal=True
    )

    folder = (
        RESULTS / "unified_final"
        / f"{dataset.lower()}_2s_10seeds_w300"
    )

    detailed_path = folder / "detailed.csv"
    summary_path = folder / "summary.csv"
    lengths_path = folder / "by_length.csv"

    if all(
        p.exists()
        for p in (
            detailed_path,
            summary_path,
            lengths_path
        )
    ):

        data = pd.read_csv(detailed_path)
        summary = pd.read_csv(summary_path)
        lengths = pd.read_csv(lengths_path)

        methods = list(ALGORITHMS)

        comparison = (
            summary.set_index("algorithm")
            .loc[methods]
            .copy()
        )

        comparison = comparison.rename(
            index=ALGORITHMS
        )

        metrics([
            ("Sequences", data["case"].nunique()),
            ("Runs (all variants)", len(data)),
            (
                "Valid structures",
                f"{100 * data['valid'].mean():.2f}%"
            ),
            ("Time budget", "2 s")
        ])

        st.subheader(
            "Hybrid vs. individual algorithms"
        )

        fields = {
            "mean_common_ratio":
                "Common UB ratio (%)",
            "mean_runtime":
                "Mean runtime (s)",
            "mean_peak_ram":
                "Mean peak RAM (MiB)",
            "optimal_count":
                "Certified optimal runs",
            "mean_contacts":
                "Mean contacts"
        }

        if dataset == "Literature":

            fields["mean_reference_ratio"] = (
                "Literature ratio (%)"
            )

        st.dataframe(
            comparison[list(fields)]
            .rename(columns=fields)
            .round(3),
            width="stretch"
        )

        st.bar_chart(
            comparison["mean_common_ratio"]
        )

        st.caption(
            "Common upper bound attainment "
            "is not biological prediction accuracy."
        )

        st.divider()

        st.subheader("Scalability")

        metric = st.selectbox(
            "Metric",
            list(fields),
            format_func=fields.get
        )

        chart = (
            lengths[
                lengths["algorithm"].isin(methods)
            ]
            .pivot(
                index="length",
                columns="algorithm",
                values=metric
            )
            .rename(columns=ALGORITHMS)
            .sort_index()
        )

        st.line_chart(chart)

        st.caption(fields[metric])

        st.divider()

        with st.expander(
            "Ablation study — AHPFO optimization stages"
        ):

            stages = summary[
                summary["algorithm"].str.startswith(
                    "AHPFO"
                )
            ]

            st.dataframe(
                stages.set_index("algorithm")[[
                    "mean_exact_nodes",
                    "mean_common_ratio",
                    "mean_runtime",
                    "optimal_count"
                ]].round(3),
                width="stretch"
            )

            st.bar_chart(
                stages.set_index("algorithm")[
                    "mean_exact_nodes"
                ]
            )

            st.caption(
                "DFS node counts measure "
                "exact-search effort only."
            )

        st.download_button(
            "Download detailed results (CSV)",
            detailed_path.read_bytes(),
            f"{dataset.lower()}_benchmark.csv",
            "text/csv"
        )

    else:

        st.warning(
            "Final benchmark CSV files not found."
        )




# ALGORITHM ARCHITECTURE TAB

with architecture:

    st.subheader("AHPFO Optimized Architecture")

    st.graphviz_chart("""
    digraph AHPFO {

        graph [rankdir=TB, bgcolor="transparent"];

        node [
            shape=box,
            style="rounded,filled",
            color="#64748b",
            fillcolor="#1e293b",
            fontcolor="white"
        ];

        edge [color="#94a3b8"];

        Input [label="Amino Acid Sequence"];
        HP [label="HP Model"];
        Bounds [label="Parity + MINWALK Bounds"];
        Strategy [label="Adaptive Strategy"];

        Short [label="N <= 30"];
        Medium [label="31 <= N <= 64"];
        Long [label="N > 64"];

        BeamShort [label="Sparse Beam Search"];
        BeamMedium [label="Sparse / Anchored Beam"];
        BeamLong [label="Sparse Beam Search"];

        Exact [
            label="Branch and Bound\\nExposed-Site + H-Core"
        ];

        Continue [
            label="Additional Beam Search\\nIf needed"
        ];

        REMC [
            label="Replica Exchange Monte Carlo"
        ];

        Output [
            label="Best Valid Structure",
            fillcolor="#065f46"
        ];

        Input -> HP -> Bounds -> Strategy;

        Strategy -> Short -> BeamShort;
        Strategy -> Medium -> BeamMedium;
        Strategy -> Long -> BeamLong;

        BeamShort -> Exact -> Continue;
        BeamMedium -> REMC;
        BeamLong -> REMC;

        Continue -> Output;
        REMC -> Output;
    }
    """)

    st.subheader("Individual Algorithms")

    algorithms = {
        "Sparse Beam Search":
            "Keeps the most promising configurations "
            "at each search level.",

        "Branch and Bound":
            "Explores configurations using DFS and "
            "eliminates branches that cannot improve "
            "the current best solution.",

        "Replica Exchange Monte Carlo":
            "Uses multiple temperature replicas "
            "and local transformations to improve "
            "candidate structures."
    }

    for title, description in algorithms.items():
        with st.expander(title):
            st.write(description)

    st.subheader("Search-Space Optimization")

    techniques = {
        "MINWALK Upper Bound":
            "A geometric upper bound on the number "
            "of possible hydrophobic contacts.",

        "Exposed-Site Pruning":
            "Limits future contacts using available "
            "positions around hydrophobic residues.",

        "H-Core Pruning":
            "Uses geometric restrictions of the "
            "hydrophobic core to tighten the bound.",

        "Symmetry Reduction":
            "Avoids exploring equivalent rotated "
            "or reflected configurations.",

        "Sparse Bitsets":
            "Represent occupied lattice positions "
            "using compact bit blocks."
    }

    for title, description in techniques.items():
        with st.expander(title):
            st.write(description)

    st.caption(
        "AHPFO combines heuristic search, exact search "
        "and stochastic local optimization according "
        "to protein length. Anchored Beam is optional "
        "for eligible medium-length sequences."
    )

st.divider()

st.caption(
    "AI-Based Protein Structure Prediction "
    "and Optimization | 2D HP Model"
)
