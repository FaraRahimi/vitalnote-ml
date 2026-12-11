"""Pre-commit guard: block any commit that could carry MIMIC-III data.

Fails if a staged notebook has saved outputs, or if a staged file looks like a data file.
Only exception: small aggregate tables in results/*.csv (at most 100 rows).
Install once with:  cp scripts/pre-commit .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
"""
import json
import subprocess
import sys

MAX_RESULT_ROWS = 100  # results/*.csv must be small aggregate tables
DATA_SUFFIXES = (".csv", ".gz", ".pickle", ".pkl", ".parquet", ".feather", ".npy", ".npz")

staged = subprocess.run(
    ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
    capture_output=True, text=True, check=True,
).stdout.split()

problems = []
for path in staged:
    if path.startswith("results/") and path.endswith(".csv"):
        rows = sum(1 for _ in open(path)) - 1
        if rows > MAX_RESULT_ROWS:
            problems.append(f"{path}: {rows} rows, aggregate tables in results/ must stay under {MAX_RESULT_ROWS}")
    elif path.endswith(DATA_SUFFIXES):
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
