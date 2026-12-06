
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replace_once(text, old, new):

    if text.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one match: {old!r}"
        )

    return text.replace(old, new, 1)


def main():

    edits = {}

    # ==========================================
    # 1. Native C++ implementation
    # ==========================================

    path = ROOT / "src/native/hp_profiled.cpp"

    s = path.read_text(encoding="utf-8-sig")

    api_path = ROOT / "src/algorithms/ahpfo.py"

    if "AHPFO_MW_EXPOSED" in api_path.read_text():
        raise RuntimeError(
            "New mode already exists. Do not apply twice."
        )

    start = s.index("struct Exact {")
    end = s.index("int run_short(", start)

    exact = s[start:end]

    # Exposed-site data structures.

    exact = replace_once(
        exact,
        "    vector<unsigned char> grid;",
        """    vector<unsigned char> grid;

    bool use_exposed = false;

    vector<unsigned char> exposure;

    int sites[2][5] = {};"""
    )

    # Incremental exposure tracking.

    exact = replace_once(
        exact,
        "    void dfs(",
        """    int site_parity(int q) const {
        return (q % side + q / side) & 1;
    }

    void add_exposure(int q, int delta) {

        int old = exposure[q];

        if (old)
            --sites[site_parity(q)][old];

        exposure[q] = old + delta;

        if (exposure[q])
            ++sites[site_parity(q)][exposure[q]];
    }

    void init_exposed() {

        exposure.assign(grid.size(), 0);

        for (int j = 0; j < 2; ++j) {

            int q = path[j];

            if (grid[q] != 2)
                continue;

            for (int d : {1, -1, side, -side}) {

                if (!grid[q + d])
                    add_exposure(q + d, 1);
            }
        }
    }

    void place_exposed(int q, bool h) {

        if (exposure[q])
            --sites[site_parity(q)][exposure[q]];

        grid[q] = h ? 2 : 1;

        if (h) {

            for (int d : {1, -1, side, -side}) {

                if (!grid[q + d])
                    add_exposure(q + d, 1);
            }
        }
    }

    void unplace_exposed(int q, bool h) {

        if (h) {

            for (int d : {1, -1, side, -side}) {

                if (!grid[q + d])
                    add_exposure(q + d, -1);
            }
        }

        grid[q] = 0;

        if (exposure[q])
            ++sites[site_parity(q)][exposure[q]];
    }

    int exposed_capacity(int i, int p) const {

        int cap = p
            ? odd_suffix[i]
            : even_suffix[i];

        int left = cap / 2;

        bool terminal = cap % 2;

        int value = 0;

        for (int w = 4; w >= 1 && left > 0; --w) {

            int take = min(left, sites[p][w]);

            value += take * min(w, 2);

            if (terminal && take && w >= 3) {

                ++value;
                terminal = false;
            }

            left -= take;
        }

        return value;
    }

    void dfs("""
    )

    # Initialize exposure tracking at the DFS root.

    exact = replace_once(
        exact,
        "        ++nodes;",
        """        if (use_exposed && i == 2)
            init_exposed();

        ++nodes;"""
    )

    # Combine existing bounds with exposed-site bound.

    exact = replace_once(
        exact,
        "        if (ub <= best) {",
        """        if (use_exposed) {

            ub = min(
                ub,
                contacts + min(
                    a + exposed_capacity(i, 1),
                    b + exposed_capacity(i, 0)
                )
            );
        }

        if (ub <= best) {"""
    )

    # Update exposure when placing a residue.

    exact = replace_once(
        exact,
        "            grid[m.p] = h ? 2 : 1;",
        """            if (use_exposed)
                place_exposed(m.p, h);
            else
                grid[m.p] = h ? 2 : 1;"""
    )

    # Restore exposure during backtracking.

    exact = replace_once(
        exact,
        "            grid[m.p] = 0;",
        """            if (use_exposed)
                unplace_exposed(m.p, h);
            else
                grid[m.p] = 0;"""
    )

    s = s[:start] + exact + s[end:]

    # Preserve existing algorithm variants.

    for name in ("run_short", "solver_main"):

        old = (
            f"int {name}(int argc, char** argv, "
            "bool use_minwalk = false) {"
        )

        new = (
            f"int {name}(int argc, char** argv, "
            "bool use_minwalk = false, "
            "bool use_exposed = false) {"
        )

        s = replace_once(s, old, new)

    # Enable the optimization in hybrid exact search.

    s = replace_once(
        s,
        "// Reuse Sparse solution as incumbent.",
        """ex.use_exposed = use_exposed;

                // Reuse Sparse solution as incumbent."""
    )

    s = replace_once(
        s,
        "return run_short(argc, argv, use_minwalk);",
        """return run_short(
            argc,
            argv,
            use_minwalk,
            use_exposed
        );"""
    )

    edits[path] = s

    # ==========================================
    # 2. Native comparison dispatcher
    # ==========================================

    path = ROOT / "src/build_comparison.py"

    s = path.read_text(encoding="utf-8-sig")

    s = replace_once(
        s,
        'mode == "AHPFO_MW_BOUND") {',
        'mode == "AHPFO_MW_BOUND" || '
        'mode == "AHPFO_MW_EXPOSED") {'
    )

    s = replace_once(
        s,
        'return solver_main(6, args, mode == "AHPFO_MW_BOUND");',
        'return solver_main('
        '6, args, mode != "AHPFO", '
        'mode == "AHPFO_MW_EXPOSED");'
    )

    edits[path] = s

    # ==========================================
    # 3. Python algorithm interface
    # ==========================================

    path = ROOT / "src/algorithms/ahpfo.py"

    s = path.read_text(encoding="utf-8-sig")

    s = replace_once(
        s,
        '"REMC", "AHPFO_MW_BOUND")',
        '"REMC", "AHPFO_MW_BOUND", '
        '"AHPFO_MW_EXPOSED")'
    )

    edits[path] = s

    # ==========================================
    # 4. Streamlit algorithm selector
    # ==========================================

    path = ROOT / "app.py"

    s = path.read_text(encoding="utf-8-sig")

    s = replace_once(
        s,
        '"AHPFO_MW_BOUND": "AHPFO + MINWALK Bound",',
        '"AHPFO_MW_BOUND": "AHPFO + MINWALK Bound",\n'
        '    "AHPFO_MW_EXPOSED": '
        '"AHPFO + MINWALK Exposed Sites",'
    )

    edits[path] = s

    # ==========================================
    # 5. Save only after validation
    # ==========================================

    for path, content in edits.items():

        path.write_text(
            content,
            encoding="utf-8"
        )

        print(
            "Updated:",
            path.relative_to(ROOT)
        )


if __name__ == "__main__":
    main()
