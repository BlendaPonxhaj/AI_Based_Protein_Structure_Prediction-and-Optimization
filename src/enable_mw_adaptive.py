
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

OLD = "AHPFO_MW_BEAM"
NEW = "AHPFO_MW_ADAPTIVE"


def replace_once(text, old, new):

    if text.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one match: {old!r}"
        )

    return text.replace(old, new, 1)


def regex_once(text, pattern, replacement):

    updated, count = re.subn(
        pattern,
        replacement,
        text
    )

    if count != 1:
        raise RuntimeError(
            f"Expected one match, found {count}: {pattern}"
        )

    return updated


def main():

    native = ROOT / "src/native/hp_profiled.cpp"
    build = ROOT / "src/build_comparison.py"
    api = ROOT / "src/algorithms/ahpfo.py"
    app = ROOT / "app.py"

    files = {
        p: p.read_text(encoding="utf-8-sig")
        for p in (native, build, api, app)
    }

    if NEW in files[api]:

        print(
            "Adaptive mode already registered. "
            "No changes made."
        )

        return

    if OLD not in files[api] or OLD not in files[build]:

        raise RuntimeError(
            "Integrate MW Beam first."
        )

    # ==========================================
    # 1. Native C++ implementation
    # ==========================================

    s = files[native]

    for name in ("run_long", "solver_main"):

        s = regex_once(
            s,
            rf"(int\s+{name}\s*\([^)]*"
            rf"\bbool\s+use_beam_core\s*=\s*false)"
            rf"\s*\)",
            r"\1, bool use_adaptive = false)"
        )

    start = s.index("int run_long(")

    end = s.index(
        "int solver_main(",
        start
    )

    long_code = s[start:end]

    # Adaptive budget allocation based on
    # the current certified optimality gap.

    long_code = regex_once(
        long_code,
        r"beam\.run\("
        r"\s*width\s*,"
        r"\s*restarts\s*,"
        r"\s*true\s*,"
        r"\s*seed\s*\);",
        """if (!use_adaptive) {

            beam.run(
                width,
                restarts,
                true,
                seed
            );

        } else if (beam.best_contacts < tight_bound) {

            // Absolute deadlines relative
            // to beam.start.

            const bool long_protein =
                beam.n > 64;

            const double probe_share =
                long_protein ? .35 : .15;

            beam.deadline_s =
                budget * probe_share;

            beam.run(
                width,
                restarts,
                true,
                seed
            );

            const int gap = max(
                0,
                tight_bound - beam.best_contacts
            );

            if (gap > 0) {

                double beam_share;

                if (long_protein) {

                    beam_share =
                        gap <= 2 ? .45 :
                        gap <= 5 ? .60 :
                                   .70;

                } else {

                    beam_share =
                        gap <= 2 ? .20 :
                        gap <= 5 ? .25 :
                                   .30;
                }

                beam.deadline_s =
                    budget * beam_share;

                beam.run(
                    width,
                    restarts,
                    false,
                    seed
                );
            }
        }"""
    )

    s = (
        s[:start]
        + long_code
        + s[end:]
    )

    s = regex_once(
        s,
        r"(return\s+run_long\("
        r"\s*7\s*,"
        r"\s*args\s*,"
        r"\s*use_minwalk\s*,"
        r"\s*use_beam_core)"
        r"\s*\);",
        r"\1, use_adaptive);"
    )

    files[native] = s

    # ==========================================
    # 2. Native comparison dispatcher
    # ==========================================

    s = files[build]

    expression = f'mode == "{OLD}"'

    s = s.replace(
        expression,
        f'({expression} || mode == "{NEW}")'
    )

    s = regex_once(
        s,
        r"(return\s+solver_main\("
        r"\s*6\s*,"
        r"\s*args\s*,"
        r"[^;]*?)\s*\);",
        rf'\1, mode == "{NEW}");'
    )

    files[build] = s

    # ==========================================
    # 3. Python algorithm interface
    # ==========================================

    files[api] = regex_once(
        files[api],
        rf'(\bMETHODS\s*=\s*\([^)]*"{OLD}")'
        rf'\s*,?\s*\)',
        rf'\1, "{NEW}")'
    )

    # ==========================================
    # 4. Streamlit interface
    # ==========================================

    files[app] = replace_once(
        files[app],
        f'"{OLD}": '
        '"AHPFO + MINWALK Sparse Beam",',

        f'"{OLD}": '
        '"AHPFO + MINWALK Sparse Beam",\n'

        f'    "{NEW}": '
        '"AHPFO + MINWALK Adaptive",'
    )

    # ==========================================
    # 5. Save validated changes
    # ==========================================

    for path, content in files.items():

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
