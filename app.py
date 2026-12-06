
import io
import json

from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from src.algorithms.ahpfo import run, normalize
from src.benchmark_literature import CASES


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
    "AHPFO": "AHPFO Anchored",
    "AHPFO_MW_BOUND": "AHPFO + MINWALK Bound",
    "AHPFO_MW_EXPOSED": "AHPFO + MINWALK Exposed Sites",
    "AHPFO_MW_CORE": "AHPFO + MINWALK H-Core",
    "AHPFO_MW_BEAM": "AHPFO + MINWALK Sparse Beam",
    "AHPFO_MW_ADAPTIVE": "AHPFO + MINWALK Adaptive",
    "AHPFO_MW_INCREMENTAL": "AHPFO + MINWALK Incremental",
    "BEAM": "Sparse Beam Search",
    "EXACT": "Exact DFS + Branch-and-Bound",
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
            use_container_width=True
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

            st.pyplot(fig, use_container_width=False)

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
                    use_container_width=True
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
            use_container_width=True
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
            use_container_width=True
        )

        st.download_button(
            "Download convergence data (CSV)",
            history.to_csv(index=False),
            "convergence.csv",
            "text/csv"
        )


# BENCHMARK RESULTS TAB

with benchmark:

    st.subheader("Complete experimental evaluation")

    ultimate_path = (
        RESULTS / "ultimate_validation" / "detailed.csv"
    )

    if ultimate_path.exists():

        all_results = pd.read_csv(ultimate_path)

        final = all_results[
            all_results["algorithm"] == "Anchored"
        ]

        literature = final[
            final["dataset"] == "Literature"
        ]

        if not final.empty:

            metrics([
                ("Literature ratio",
                 f"{literature['reference_ratio'].mean():.2f}%"),
                ("Mean execution time",
                 f"{final['wall'].mean():.4f} s"),
                ("Mean peak RAM",
                 f"{final['peak_ram_mib'].mean():.2f} MiB"),
                ("Runs", len(final))
            ])

            metrics([
                ("UB ratio",
                 f"{final['upper_ratio'].mean():.2f}%"),
                ("Proven optimal",
                 int((final["status"] == "OPTIMAL").sum())),
                ("Valid structures",
                 f"{int(final['valid'].sum())}/{len(final)}"),
                ("Overruns", int(final["overrun"].sum()))
            ])

            summary = literature.groupby(
                ["case", "length"],
                sort=False
            ).agg(
                Upper_Bound=("upper_bound", "first"),
                Reference=("reference", "first"),
                Best=("contacts", "max"),
                Mean=("contacts", "mean"),
                Time=("wall", "mean")
            ).reset_index()

            st.dataframe(
                summary.round(4),
                hide_index=True,
                use_container_width=True
            )

            st.download_button(
                "Download full benchmark (CSV)",
                ultimate_path.read_bytes(),
                "ultimate_benchmark.csv",
                "text/csv"
            )

    else:

        st.warning("Ultimate benchmark CSV not found.")

    st.divider()

    st.subheader("Individual algorithm comparison")

    component_dir = RESULTS / "component_comparison"

    comparison_path = component_dir / "detailed.csv"

    if comparison_path.exists():

        data = pd.read_csv(comparison_path)

        summary = data.groupby(
            "algorithm",
            sort=False
        ).agg(
            Runs=("contacts", "size"),
            Upper_ratio=("upper_ratio", "mean"),
            Reference_ratio=("reference_ratio", "mean"),
            Mean_time=("wall_seconds", "mean"),
            Peak_RAM=("peak_ram_mib", "mean"),
            Time_to_best=("time_to_best", "mean")
        )

        st.dataframe(
            summary.round(4),
            use_container_width=True
        )

        st.bar_chart(
            summary[["Upper_ratio", "Reference_ratio"]]
        )

        search_columns = [
            "sparse_generated",
            "anchor_generated",
            "exact_nodes",
            "remc_attempts",
            "sparse_pruning_pct",
            "anchor_pruning_pct"
        ]

        available = [
            c for c in search_columns
            if c in data.columns
        ]

        if available:

            st.subheader("Mean search effort")

            st.dataframe(
                data.groupby("algorithm")[available]
                .mean().round(2),
                use_container_width=True
            )

        st.caption(
            "100 recorded runs on 10 sequences. "
            "The reference ratio uses only four "
            "literature sequences in this experiment."
        )

        st.download_button(
            "Download component comparison (CSV)",
            comparison_path.read_bytes(),
            "component_comparison.csv",
            "text/csv"
        )

        st.subheader("Convergence comparison")

        figures = sorted(
            component_dir.glob("convergence_*.png")
        )

        if figures:

            chosen = st.selectbox(
                "Benchmark case",
                figures,
                format_func=lambda p: p.stem.replace(
                    "convergence_", ""
                )
            )

            st.image(
                str(chosen),
                use_container_width=True
            )

        st.subheader("Scalability")

        for field in (
            "upper_ratio",
            "wall_seconds",
            "peak_ram_mib"
        ):

            path = (
                component_dir
                / f"scalability_{field}.png"
            )

            if path.exists():

                st.image(
                    str(path),
                    use_container_width=True
                )

    else:

        st.warning("Component comparison CSV not found.")

    st.caption(
        "Benchmark statistics are loaded from "
        "saved experimental results."
    )


# ALGORITHM ARCHITECTURE TAB

with architecture:

    st.subheader("AHPFO Anchored architecture")

    st.graphviz_chart("""
    digraph AHPFO {
        graph [bgcolor="transparent", rankdir=TB];

        node [
            shape=box,
            style="rounded,filled",
            color="#64748b",
            fillcolor="#1e293b",
            fontcolor="white"
        ];

        edge [color="#94a3b8"];

        Input [label="Amino Acid / HP Sequence"];
        Convert [label="HP Conversion and Validation"];
        Select [label="Adaptive Strategy Selection"];

        Short [label="N <= 30"];
        Medium [label="31 <= N <= 64"];
        Long [label="N > 64"];

        Exact [label="Sparse Beam + Exact DFS + B&B"];
        Anchor [label="Sparse Beam + Anchored + REMC"];
        REMC [label="80% Sparse Beam + 20% REMC"];

        Output [
            label="Best Protein Structure",
            fillcolor="#065f46"
        ];

        Stats [label="Statistics and Convergence"];

        Input -> Convert -> Select;

        Select -> Short -> Exact;
        Select -> Medium -> Anchor;
        Select -> Long -> REMC;

        Exact -> Output;
        Anchor -> Output;
        REMC -> Output;

        Output -> Stats;
    }
    """)

    components = {
        "Sparse Beam Search":
            "Heuristic exploration with a limited beam width.",
        "Branch-and-Bound":
            "Pruning using admissible contact bounds.",
        "Exact DFS":
            "Optimality certification for short proteins.",
        "Anchored Beam":
            "Bidirectional construction for eligible sequences.",
        "Replica Exchange Monte Carlo":
            "Local optimization with multiple temperatures.",
        "Pull and Pivot Moves":
            "Transformations of complete protein structures.",
        "Sparse Bitsets":
            "Memory-efficient occupancy representation.",
        "Geometric Upper Bound":
            "A mathematical upper bound on H-H contacts."
    }

    for title, explanation in components.items():

        with st.expander(title):

            st.write(explanation)

    st.caption(
        "Anchored Beam is enabled for eligible "
        "medium-length sequences with H-rich endpoints."
    )

st.divider()

st.caption(
    "AHPFO | AI-Based Protein Structure Prediction "
    "and Optimization | 2D HP Model"
)
