
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "native"


def main():
    source = ROOT / "hp_solver.cpp"
    executable = ROOT / "hp_solver.exe"

    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            str(source),
            "-o",
            str(executable)
        ],
        check=True
    )

    print("Compiled:", executable)


if __name__ == "__main__":
    main()
