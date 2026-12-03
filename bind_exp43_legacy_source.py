"""Relocate only the three GENTLE-family inference source bindings."""
import argparse
import copy
from pathlib import Path

from encoder_crossover.resources import LEGACY, load_spec, source_hashes
from encoder_crossover.storage import digest, read, require, verified, write


def bind(previous, destination, source):
    require(previous != destination, "Use a new output directory")
    spec = copy.deepcopy(load_spec(previous))
    plan = spec["plan"]
    rows = [r for r in spec["models"] if r["method"] in LEGACY]
    require(rows, "No registered legacy methods")
    origins = {Path(plan["sources"][r["method"]]) for r in rows}
    require(len(origins) == 1, "Expected one shared historical source root")
    old = origins.pop()
    refs = []
    for ref in plan["source_files"]:
        path = Path(ref["path"])
        if old / "rlkit" in path.parents:
            new = dict(ref, path=str(source / path.relative_to(old)))
            verified(new)
            refs.append(new)
    require(refs and any(Path(r["path"]) == source/"rlkit/torch/autoencoder.py" for r in refs),
            "Missing registered encoder implementation")
    plan["source_files"].extend(refs)
    for row in rows:
        row["source_root"] = plan["sources"][row["method"]] = str(source)
    write(destination/"registration.json", spec)
    write(destination/"registration_hash.json", digest(spec))
    write(destination/"tasks.json", read(previous/"tasks.json"))
    write(destination/"implementation.json", source_hashes())
    print("Verified", len(refs), "source files; rebound", len(rows), "model slots:", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("from-run", "out", "source"):
        parser.add_argument("--"+option, required=True, type=Path)
    args = parser.parse_args()
    bind(args.from_run.resolve(), args.out.resolve(), args.source.resolve())
