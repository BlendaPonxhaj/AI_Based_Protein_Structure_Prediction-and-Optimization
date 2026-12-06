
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
    # 1. Native Sparse Beam implementation
    # ==========================================

    path = ROOT / "src/native/hp_profiled.cpp"

    s = path.read_text(encoding="utf-8-sig")

    # Sparse projection data structure.

    s = replace_once(
        s,
        "struct State {",
        """// Projection-based geometric bound.
struct BeamCoreProjection {

    SparseBits rows, cols;

    int r = 0;
    int c = 0;

    void add(int x, int y) {

        if (!rows.has(y)) {
            rows.set(y);
            ++r;
        }

        if (!cols.has(x)) {
            cols.set(x);
            ++c;
        }
    }
};

struct State {"""
    )

    # Extend Beam state.

    s = replace_once(
        s,
        "    SparseBits occupied, hydrophobic;",
        """    SparseBits occupied, hydrophobic;

    BeamCoreProjection core;"""
    )

    # Geometric preprocessing and dynamic bound.

    s = replace_once(
        s,
        "    bool warm_used=false;",
        """    bool warm_used=false;

    bool use_beam_core=false;

    vector<unsigned char> core_selected;
    vector<int> core_semi;

    int core_area=0;
    int core_base=0;

    void enable_beam_core() {

        use_beam_core=true;

        core_selected.assign(n, 0);

        int h=0;
        int hh=0;

        for (int i=0; i<n; ++i) {

            bool singlet =
                i>0 &&
                i+1<n &&
                seq[i]=='P' &&
                seq[i-1]=='H' &&
                seq[i+1]=='H';

            core_selected[i] =
                seq[i]=='H' || singlet;

            core_area += core_selected[i];

            h += seq[i]=='H';

            hh +=
                i>0 &&
                seq[i]=='H' &&
                seq[i-1]=='H';
        }

        core_base=2*h-hh;

        int d=core_area+1;

        core_semi.assign(
            d*d,
            2*core_area+1
        );

        // Dynamic programming table.

        for (int r=core_area; r>=0; --r) {

            for (int c=core_area; c>=0; --c) {

                int& v=core_semi[r*d+c];

                if (r*c>=core_area)
                    v=r+c;

                if (r<core_area)
                    v=min(
                        v,
                        core_semi[(r+1)*d+c]
                    );

                if (c<core_area)
                    v=min(
                        v,
                        core_semi[r*d+c+1]
                    );
            }
        }
    }

    int beam_core_upper(
        const State& s,
        int i,
        int q
    ) const {

        int r=s.core.r;
        int c=s.core.c;

        if (core_selected[i]) {

            r += !s.core.rows.has(q/side);

            c += !s.core.cols.has(q%side);
        }

        return core_base
            - core_semi[r*(core_area+1)+c];
    }"""
    )

    # Initialize projection metadata.

    s = replace_once(
        s,
        "            set(s.occupied,p);",
        """            set(s.occupied,p);

            if (use_beam_core && core_selected[i])
                s.core.add(p%side,p/side);"""
    )

    # Apply the geometric bound before
    # candidate creation and ranking.

    s = replace_once(
        s,
        "                        if(upper<=best_contacts) {",
        """                        if (use_beam_core)
                            upper=min(
                                upper,
                                beam_core_upper(s,i,q)
                            );

                        if(upper<=best_contacts) {"""
    )

    # Update metadata only for surviving
    # candidates selected by Beam Search.

    s = replace_once(
        s,
        "                set(child.occupied,c.pos);",
        """                set(child.occupied,c.pos);

                if (
                    use_beam_core &&
                    bounded &&
                    core_selected[i]
                ) {
                    child.core.add(
                        c.pos%side,
                        c.pos/side
                    );
                }"""
    )

    # ==========================================
    # 2. Enable optimization for long proteins
    # ==========================================

    s = replace_once(
        s,
        "int run_long(int argc, char** argv, "
        "bool use_minwalk = false) {",
        "int run_long(int argc, char** argv, "
        "bool use_minwalk = false, "
        "bool use_beam_core = false) {"
    )

    s = replace_once(
        s,
        "        beam.bound = tight_bound;",
        """        beam.bound = tight_bound;

        if (use_beam_core)
            beam.enable_beam_core();"""
    )

    s = replace_once(
        s,
        "int solver_main(int argc, char** argv, "
        "bool use_minwalk = false, "
        "bool use_exposed = false, "
        "bool use_core = false) {",
        "int solver_main(int argc, char** argv, "
        "bool use_minwalk = false, "
        "bool use_exposed = false, "
        "bool use_core = false, "
        "bool use_beam_core = false) {"
    )

    s = replace_once(
        s,
        "return run_long(7, args, use_minwalk);",
        """return run_long(
        7,
        args,
        use_minwalk,
        use_beam_core
    );"""
    )

    edits[path] = s

    # ==========================================
    # 3. Native comparison dispatcher
    # ==========================================

    path = ROOT / "src/build_comparison.py"

    s = path.read_text(encoding="utf-8-sig")

    s = replace_once(
        s,
        'mode == "AHPFO_MW_CORE") {',
        'mode == "AHPFO_MW_CORE" || '
        'mode == "AHPFO_MW_BEAM") {'
    )

    s = replace_once(
        s,
        'mode == "AHPFO_MW_EXPOSED" || '
        'mode == "AHPFO_MW_CORE", '
        'mode == "AHPFO_MW_CORE");',
        'mode == "AHPFO_MW_EXPOSED" || '
        'mode == "AHPFO_MW_CORE" || '
        'mode == "AHPFO_MW_BEAM", '
        'mode == "AHPFO_MW_CORE" || '
        'mode == "AHPFO_MW_BEAM", '
        'mode == "AHPFO_MW_BEAM");'
    )

    edits[path] = s

    # ==========================================
    # 4. Python algorithm interface
    # ==========================================

    path = ROOT / "src/algorithms/ahpfo.py"

    s = path.read_text(encoding="utf-8-sig")

    s = replace_once(
        s,
        '"AHPFO_MW_CORE")',
        '"AHPFO_MW_CORE", "AHPFO_MW_BEAM")'
    )

    edits[path] = s

    # ==========================================
    # 5. Streamlit interface
    # ==========================================

    path = ROOT / "app.py"

    s = path.read_text(encoding="utf-8-sig")

    s = replace_once(
        s,
        '"AHPFO_MW_CORE": "AHPFO + MINWALK H-Core",',
        '"AHPFO_MW_CORE": "AHPFO + MINWALK H-Core",\n'
        '    "AHPFO_MW_BEAM": '
        '"AHPFO + MINWALK Sparse Beam",'
    )

    edits[path] = s

    # ==========================================
    # 6. Save after validating all replacements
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
