
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def replace_once(text, old, new):

    if text.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one match: {old!r}"
        )

    return text.replace(old, new, 1)


CORE = r'''// MINWALK-inspired geometric bound.
struct CoreBound {

    vector<unsigned char> selected;

    vector<uint64_t> row_a, row_p;
    vector<uint64_t> col_a, col_p;

    vector<int> semi;

    int side = 0;
    int area = 0;
    int base = 0;

    int rows = 0;
    int cols = 0;
    int splits = 0;

    // Count mandatory runs separated by fixed
    // excluded polar residues.

    static int runs(uint64_t a, uint64_t p) {

        int count = 0;

        while (a) {

            ++count;

            uint64_t first =
                a & (uint64_t(0) - a);

            uint64_t after =
                p & ~(first - 1);

            if (!after)
                break;

            uint64_t barrier =
                after & (uint64_t(0) - after);

            a &= ~(barrier - 1);
        }

        return count;
    }

    // Initialize the geometric representation.

    void init(const string& seq, int grid_side) {

        side = grid_side;

        if (side > 64)
            throw runtime_error(
                "Core grid too wide"
            );

        int n = int(seq.size());

        int h = 0;
        int hh = 0;

        selected.assign(n, 0);

        area = rows = cols = splits = 0;

        for (int i = 0; i < n; ++i) {

            bool singlet =
                i > 0 &&
                i + 1 < n &&
                seq[i] == 'P' &&
                seq[i-1] == 'H' &&
                seq[i+1] == 'H';

            selected[i] =
                seq[i] == 'H' || singlet;

            area += selected[i];

            h += seq[i] == 'H';

            hh +=
                i > 0 &&
                seq[i-1] == 'H' &&
                seq[i] == 'H';
        }

        base = 2*h - hh;

        row_a.assign(side, 0);
        row_p.assign(side, 0);

        col_a.assign(side, 0);
        col_p.assign(side, 0);

        // Precompute the minimum possible
        // row + column count satisfying r*c >= area.

        int d = area + 1;

        semi.assign(d*d, 2*area + 1);

        for (int r = area; r >= 0; --r) {

            for (int c = area; c >= 0; --c) {

                int& v = semi[r*d+c];

                if (r*c >= area)
                    v = r+c;

                if (r < area)
                    v = min(
                        v,
                        semi[(r+1)*d+c]
                    );

                if (c < area)
                    v = min(
                        v,
                        semi[r*d+c+1]
                    );
            }
        }
    }

    // Incrementally update one row or column.

    void toggle_line(
        uint64_t& a,
        uint64_t& p,
        uint64_t bit,
        bool member,
        int& lines
    ) {

        int before = a != 0;

        int old = runs(a, p) - before;

        if (member)
            a ^= bit;
        else
            p ^= bit;

        int after = a != 0;

        lines += after - before;

        splits +=
            runs(a, p) - after - old;
    }

    // Apply placement or undo placement.
    // XOR allows reversible DFS updates.

    void toggle(int i, int q) {

        int x = q % side;
        int y = q / side;

        toggle_line(
            row_a[y],
            row_p[y],
            uint64_t(1) << x,
            selected[i],
            rows
        );

        toggle_line(
            col_a[x],
            col_p[x],
            uint64_t(1) << y,
            selected[i],
            cols
        );
    }

    // Constant-time lookup of the geometric bound.

    int upper() const {

        return base
            - semi[rows*(area+1)+cols]
            - splits;
    }
};

'''


def main():

    edits = {}

    # ==========================================
    # 1. Native C++ implementation
    # ==========================================

    path = ROOT / "src/native/hp_profiled.cpp"

    s = path.read_text(
        encoding="utf-8-sig"
    )

    api_path = ROOT / "src/algorithms/ahpfo.py"

    if "AHPFO_MW_CORE" in api_path.read_text():

        raise RuntimeError(
            "H-Core mode already exists. "
            "Do not apply twice."
        )

    # Add geometric data structure.

    s = replace_once(
        s,
        "struct Exact {",
        CORE + "struct Exact {"
    )

    start = s.index("struct Exact {")

    end = s.index("int run_short(", start)

    ex = s[start:end]

    # Add optional H-Core optimization.

    ex = replace_once(
        ex,
        "    bool use_exposed = false;",
        "    bool use_exposed = false;\n"
        "    bool use_core = false;\n"
        "    CoreBound core;"
    )

    # Initialize geometric information
    # at the DFS root.

    ex = replace_once(
        ex,
        "        ++nodes;",
        """        if (use_core && i == 2) {

            core.init(seq, side);

            core.toggle(0, path[0]);

            core.toggle(1, path[1]);
        }

        ++nodes;"""
    )

    # Combine the geometric bound
    # with existing admissible bounds.

    ex = replace_once(
        ex,
        "        if (ub <= best) {",
        """        if (use_core)
            ub = min(ub, core.upper());

        if (ub <= best) {"""
    )

    # Update H-Core on placement.

    ex = replace_once(
        ex,
        "            dfs(\n"
        "                i + 1,",
        """            if (use_core)
                core.toggle(i, m.p);

            dfs(
                i + 1,"""
    )

    # Restore H-Core during backtracking.

    ex = replace_once(
        ex,
        "            // Backtracking.",
        """            if (use_core)
                core.toggle(i, m.p);

            // Backtracking."""
    )

    s = s[:start] + ex + s[end:]

    # Preserve the previous algorithm variants.

    for name in ("run_short", "solver_main"):

        old = (
            f"int {name}(int argc, char** argv, "
            "bool use_minwalk = false, "
            "bool use_exposed = false) {"
        )

        new = (
            f"int {name}(int argc, char** argv, "
            "bool use_minwalk = false, "
            "bool use_exposed = false, "
            "bool use_core = false) {"
        )

        s = replace_once(s, old, new)

    # Enable H-Core inside hybrid exact search.

    s = replace_once(
        s,
        "ex.use_exposed = use_exposed;",
        "ex.use_exposed = use_exposed;\n"
        "                ex.use_core = use_core;"
    )

    # Support both single-line and multi-line
    # run_short calls.

    pattern = (
        r"return\s+run_short\("
        r"\s*argc,\s*argv,"
        r"\s*use_minwalk,"
        r"\s*use_exposed\s*\);"
    )

    s, count = re.subn(
        pattern,
        "return run_short("
        "argc, argv, use_minwalk, "
        "use_exposed, use_core);",
        s
    )

    if count != 1:

        raise RuntimeError(
            "Unexpected run_short call"
        )

    edits[path] = s

    # ==========================================
    # 2. Native comparison dispatcher
    # ==========================================

    path = ROOT / "src/build_comparison.py"

    s = path.read_text(
        encoding="utf-8-sig"
    )

    s = replace_once(
        s,
        'mode == "AHPFO_MW_EXPOSED") {',
        'mode == "AHPFO_MW_EXPOSED" || '
        'mode == "AHPFO_MW_CORE") {'
    )

    s = replace_once(
        s,
        'mode != "AHPFO", '
        'mode == "AHPFO_MW_EXPOSED");',
        'mode != "AHPFO", '
        'mode == "AHPFO_MW_EXPOSED" || '
        'mode == "AHPFO_MW_CORE", '
        'mode == "AHPFO_MW_CORE");'
    )

    edits[path] = s

    # ==========================================
    # 3. Python algorithm interface
    # ==========================================

    path = ROOT / "src/algorithms/ahpfo.py"

    s = path.read_text(
        encoding="utf-8-sig"
    )

    s = replace_once(
        s,
        '"AHPFO_MW_EXPOSED")',
        '"AHPFO_MW_EXPOSED", "AHPFO_MW_CORE")'
    )

    edits[path] = s

    # ==========================================
    # 4. Streamlit algorithm selector
    # ==========================================

    path = ROOT / "app.py"

    s = path.read_text(
        encoding="utf-8-sig"
    )

    s = replace_once(
        s,
        '"AHPFO_MW_EXPOSED": '
        '"AHPFO + MINWALK Exposed Sites",',
        '"AHPFO_MW_EXPOSED": '
        '"AHPFO + MINWALK Exposed Sites",\n'
        '    "AHPFO_MW_CORE": '
        '"AHPFO + MINWALK H-Core",'
    )

    edits[path] = s

    # ==========================================
    # 5. Save validated changes
    # ==========================================

    for path, text in edits.items():

        path.write_text(
            text,
            encoding="utf-8"
        )

        print(
            "Updated:",
            path.relative_to(ROOT)
        )


if __name__ == "__main__":
    main()
