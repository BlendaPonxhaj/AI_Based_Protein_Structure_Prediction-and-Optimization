
"""Build experimental H-core-guided C++ Beam+B&B."""

from pathlib import Path
import subprocess
import sys

NATIVE = Path(__file__).resolve().parent / "native"
SRC = NATIVE / "beam_hp_sparse.cpp"
OUT = NATIVE / "beam_hp_hcore.cpp"
EXE = NATIVE / (
    "beam_hp_hcore.exe"
    if sys.platform == "win32" else "beam_hp_hcore"
)


def change(text, old, new, name):
    if text.count(old) != 1:
        raise RuntimeError(
            f"Could not find {name}; source differs"
        )
    return text.replace(old, new, 1)


def generate():
    s = SRC.read_text(encoding="utf-8-sig")

    s = change(
        s,
        "int hc=0, hx=0, hy=0, hs=0;",
        "int hc=0, hx=0, hy=0, hs=0, core=0;",
        "State fields"
    )

    s = change(
        s,
        "int parent, pos, contacts, oe, oo, hc, hx, hy, hs;",
        "int parent, pos, contacts, oe, oo, hc, hx, hy, hs, core;",
        "Candidate fields"
    )

    s = change(
        s,
        "double deadline_s, compact=.2, jitter=.3, bound_weight=.07;",
        "double deadline_s, compact=.2, jitter=.3, bound_weight=.07, core_weight=0.0;",
        "Search fields"
    )

    marker = (
        "                    int oe=s.open_even;\n"
        "                    int oo=s.open_odd;"
    )

    core_logic = """
                    // Potential future H-H contact sites.
                    // Used only for ranking, not B&B pruning.
                    int core=s.core;

                    if(core_weight>0.0) {
                        core-=max(0,adj-1);

                        if(is_h) {
                            for(int t=0;t<4;++t) {
                                int a=neigh(q,t);

                                if(has(s.occupied,a))
                                    continue;

                                int nh=0;

                                for(int z=0;z<4;++z)
                                    nh+=int(
                                        has(
                                            s.hydrophobic,
                                            neigh(a,z)
                                        )
                                    );

                                if(nh>0)
                                    ++core;
                            }
                        }
                    }

"""

    s = change(
        s, marker, core_logic + marker,
        "core potential"
    )

    s = change(
        s,
        "                        +jitter*uniform(rng);",
        "                        +core_weight*core\n"
        "                        +jitter*uniform(rng);",
        "candidate score"
    )

    s = change(
        s,
        "                        hs,\n"
        "                        s.turned||py!=0, candidates.size()});",
        "                        hs,\n"
        "                        core,\n"
        "                        s.turned||py!=0, candidates.size()});",
        "candidate construction"
    )

    s = change(
        s,
        "                child.hs=c.hs;\n"
        "                child.turned=c.turned;",
        "                child.hs=c.hs;\n"
        "                child.core=c.core;\n"
        "                child.turned=c.turned;",
        "State update"
    )

    hybrid = """    void run_hybrid(
        int width,
        int max_restarts,
        uint64_t seed,
        double base_share,
        double hcore_weight
    ) {
        if(n<70) {
            core_weight=0.0;
            run(width,max_restarts,true,seed);
            return;
        }

        const double full_budget=deadline_s;

        // Phase 1: original Sparse.
        core_weight=0.0;
        deadline_s=full_budget*base_share;
        run(width,max_restarts,true,seed);

        // Phase 2: H-core guidance.
        // Keep the best structure from Phase 1.
        core_weight=hcore_weight;
        deadline_s=full_budget;
        run(width,max_restarts,false,seed);
    }

"""

    s = change(
        s,
        "    void output() const {",
        hybrid + "    void output() const {",
        "hybrid search"
    )

    s = change(
        s,
        "if(argc!=6) {",
        "if(argc!=6 && argc!=7 && argc!=8) {",
        "main argc"
    )

    s = change(
        s,
        "WIDTH SECONDS RESTARTS\\n",
        "WIDTH SECONDS RESTARTS "
        "[BASE_SHARE] [HCORE_WEIGHT]\\n",
        "usage help"
    )

    s = change(
        s,
        "int restarts=stoi(argv[5]);",
        "int restarts=stoi(argv[5]);\n"
        "        double base_share="
        "(argc>=7)?stod(argv[6]):0.40;\n"
        "        double hcore_weight="
        "(argc>=8)?stod(argv[7]):0.50;",
        "arguments"
    )

    s = change(
        s,
        "            || seconds>600",
        "            || seconds>600\n"
        "            || base_share<=0.0 "
        "|| base_share>=1.0\n"
        "            || hcore_weight<0.0 "
        "|| hcore_weight>3.0",
        "argument validation"
    )

    s = change(
        s,
        """        search.run(
            width,
            restarts,
            true,
            seed
        );""",
        """        search.run_hybrid(
            width,
            restarts,
            seed,
            base_share,
            hcore_weight
        );""",
        "run call"
    )

    OUT.write_text(s, encoding="utf-8")
    return OUT


def main():
    cpp = generate()

    subprocess.run(
        [
            "g++", "-O3", "-std=c++17",
            "-o", str(EXE), str(cpp)
        ],
        check=True
    )

    print("Compiled:", EXE)

    original = NATIVE / (
        "beam_hp_sparse.exe"
        if sys.platform == "win32"
        else "beam_hp_sparse"
    )

    if not original.is_file():
        return

    seq = "HPPHHPHPPHHPPHPHHPHPPHHPHPPHHPPHHPHPHPPH"

    for seed in (1, 7, 41):
        args = [seq, str(seed), "300", "5", "2"]
        outputs = []

        for binary in (original, EXE):
            p = subprocess.run(
                [str(binary), *args],
                capture_output=True,
                text=True,
                check=True
            )

            lines = p.stdout.strip().splitlines()
            fields = lines[0].split()

            # Ignore elapsed time, which naturally varies.
            outputs.append(
                (fields[:3] + fields[4:], lines[1])
            )

        if outputs[0] != outputs[1]:
            raise AssertionError(
                "Regression failed for N=40"
            )

    print(
        "PASS: N=40 original and new engines "
        "give identical results"
    )


if __name__ == "__main__":
    main()
