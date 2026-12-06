
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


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

    s = replace_once(
        s,
        "struct Counts {",
        """// MINWALK-inspired area bound for H and HPH singlets.
static int minwalk_area_bound(const string& seq) {
    int h = 0, hh = 0, ps = 0;

    for (int i = 0; i < int(seq.size()); ++i) {
        h += seq[i] == 'H';

        if (i > 0 && seq[i-1] == 'H' && seq[i] == 'H')
            ++hh;

        if (i > 0 && i+1 < int(seq.size()) &&
            seq[i-1] == 'H' &&
            seq[i] == 'P' &&
            seq[i+1] == 'H')
            ++ps;
    }

    int root = 0;

    while (root * root < 4 * (h + ps))
        ++root;

    return max(0, 2*h - hh - root);
}

struct Counts {"""
    )

    # Preserve original AHPFO as baseline.

    for name in ("run_short", "run_long", "solver_main"):

        s = replace_once(
            s,
            f"int {name}(int argc, char** argv) {{",
            f"int {name}(int argc, char** argv, "
            "bool use_minwalk = false) {"
        )

    # Strengthen the bound for short proteins.

    s = replace_once(
        s,
        "int certified_ub = parity;",
        """int certified_ub = parity;

        if (use_minwalk) {
            certified_ub = min(
                parity,
                minwalk_area_bound(seq)
            );

            beam.bound = certified_ub;
        }"""
    )

    # Integrate MINWALK with Exact Branch-and-Bound.

    s = replace_once(
        s,
        "// Reuse Sparse solution as incumbent.",
        """if (use_minwalk) {
                    ex.upper = min(
                        ex.upper,
                        certified_ub
                    );
                }

                // Reuse Sparse solution as incumbent."""
    )

    # Share the stronger bound with heuristic search.

    s = replace_once(
        s,
        "// PHASE 3: Continue heuristic search",
        """if (use_minwalk)
                beam.bound = certified_ub;

            // PHASE 3: Continue heuristic search"""
    )

    # Preserve the parity denominator for comparison.

    s = replace_once(
        s,
        '        beam.output();\n\n'
        '        cout << "CERTIFICATE "',
        '        if (use_minwalk)\n'
        '            beam.bound = parity;\n\n'
        '        beam.output();\n\n'
        '        cout << "CERTIFICATE "'
    )

    # Apply MINWALK to medium and long proteins.

    s = replace_once(
        s,
        "const int tight_bound = min(",
        "int tight_bound = min("
    )

    s = replace_once(
        s,
        "// Stronger bound for pruning and early stopping.",
        """if (use_minwalk) {
            tight_bound = min(
                tight_bound,
                minwalk_area_bound(seq)
            );
        }

        // Stronger bound for pruning and early stopping."""
    )

    # Pass the configuration through the dispatcher.

    s = replace_once(
        s,
        "return run_short(argc, argv);",
        "return run_short(argc, argv, use_minwalk);"
    )

    s = replace_once(
        s,
        "return run_long(7, args);",
        "return run_long(7, args, use_minwalk);"
    )

    edits[path] = s

    # ==========================================
    # 2. Native algorithm dispatcher
    # ==========================================

    path = ROOT / "src/build_comparison.py"

    s = path.read_text(encoding="utf-8-sig")

    s = replace_once(
        s,
        'if (mode == "AHPFO") {',
        'if (mode == "AHPFO" || '
        'mode == "AHPFO_MW_BOUND") {'
    )

    s = replace_once(
        s,
        "return solver_main(6, args);",
        'return solver_main('
        '6, args, mode == "AHPFO_MW_BOUND");'
    )

    edits[path] = s

    # ==========================================
    # 3. Python algorithm interface
    # ==========================================

    path = ROOT / "src/algorithms/ahpfo.py"

    s = path.read_text(encoding="utf-8-sig")

    s = replace_once(
        s,
        'METHODS = ("AHPFO", "BEAM", "EXACT", "REMC")',
        'METHODS = ("AHPFO", "BEAM", "EXACT", '
        '"REMC", "AHPFO_MW_BOUND")'
    )

    edits[path] = s

    # ==========================================
    # 4. Streamlit algorithm selector
    # ==========================================

    path = ROOT / "app.py"

    s = path.read_text(encoding="utf-8-sig")

    s = replace_once(
        s,
        '"AHPFO": "AHPFO Anchored",',
        '"AHPFO": "AHPFO Anchored",\n'
        '    "AHPFO_MW_BOUND": '
        '"AHPFO + MINWALK Bound",'
    )

    edits[path] = s

    # ==========================================
    # 5. Python MINWALK upper bound
    # ==========================================

    path = ROOT / "src/minwalk_bound.py"

    s = path.read_text(encoding="utf-8-sig")

    s = replace_once(
        s,
        "from math import isqrt",
        """from math import isqrt


def ceil_sqrt(value: int) -> int:
    root = isqrt(value)
    return root + (root * root != value)"""
    )

    s = replace_once(
        s,
        "# Exact integer equivalent of floor(2 * sqrt(A)).",
        "# Exact integer equivalent of ceil(2 * sqrt(A))."
    )

    expression = "isqrt(4 * (m + p_singlets))"

    if s.count(expression) != 2:
        raise RuntimeError(
            "Unexpected Python bound implementation"
        )

    s = s.replace(
        expression,
        "ceil_sqrt(4 * (m + p_singlets))"
    )

    edits[path] = s

    # ==========================================
    # 6. Save validated changes
    # ==========================================

    for path, content in edits.items():

        path.write_text(
            content,
            encoding="utf-8"
        )

        print("Updated:", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
