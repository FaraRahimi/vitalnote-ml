"""Pre-commit guard: block any commit that could carry MIMIC-III data.

Fails if a staged notebook has saved outputs, or if a staged file looks like a data file.
Install once with:  cp scripts/pre-commit .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
"""
import json
import subprocess
import sys

DATA_SUFFIXES = (".csv", ".gz", ".pickle", ".pkl", ".parquet", ".feather", ".npy", ".npz")

staged = subprocess.run(
    ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
    capture_output=True, text=True, check=True,
).stdout.split()

problems = []
for path in staged:
    if path.endswith(DATA_SUFFIXES):
        problems.append(f"{path}: data file type, never commit data")
    if path.endswith(".ipynb"):
        nb = json.load(open(path))
        n = sum(len(c.get("outputs", [])) for c in nb["cells"] if c["cell_type"] == "code")
        if n:
            problems.append(f"{path}: {n} saved outputs, clear them first (outputs can contain patient rows)")

if problems:
    print("Commit blocked by the MIMIC data guard:")
    print("\n".join("  " + p for p in problems))
    sys.exit(1)
