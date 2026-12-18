"""Offline checks for the published analysis files. Run before changing cluster paths."""
import csv
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def check_files():
    with (ROOT / "MANIFEST.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or len({row["file"] for row in rows}) != len(rows):
        raise ValueError("Empty manifest or duplicate path")
    for row in rows:
        path = ROOT / row["file"]
        data = path.read_bytes()
        if len(data) != int(row["bytes"]) or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"File differs from release: {path}")
        if path.suffix == ".py":
            compile(data, str(path), "exec")
        elif path.suffix in (".sh", ".sbatch"):
            subprocess.run(["bash", "-n", str(path)], check=True)
    print(f"Verified {len(rows)} files and checked Python and Bash syntax.")


def check_samples():
    flies = (ROOT / "genotypes/flies_all.txt").read_text().splitlines()
    paths = (ROOT / "genotypes/angsd/bams_225.txt").read_text().splitlines()
    samples = [Path(p).stem for p in paths]
    if len(flies) != 216 or len(samples) != 225 or len(set(samples)) != 225:
        raise ValueError("Expected 216 Lewald flies and 225 unique BAMs")
    if set(samples[:216]) != set(flies) or set(samples[216:]) != {f"SRR{i}" for i in range(26544755, 26544764)}:
        raise ValueError("Check the Lewald and Chengdu sample lists")
    with (ROOT / "genotypes/angsd/c1/groups.tsv").open() as stream:
        groups = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            group, run = row["group"], row["run"]
            if run in groups.setdefault(group, set()):
                raise ValueError(f"Duplicate run in {group}: {run}")
            groups[group].add(run)
    expected = {f"{inv}_{arm}" for inv in ("In2RA", "In3RA", "In3RB", "InXA") for arm in ("anc", "der")}
    if set(groups) != expected | {"mixed"} or any(len(g) != 20 or not g.issubset(flies) for g in groups.values()):
        raise ValueError("Expected 20 Lewald flies per group, including the mixed control")
    print("Verified the BAM list and eight arrangement groups plus the mixed control.")


if __name__ == "__main__":
    check_files()
    check_samples()
