"""Build the five-method release index from the server's native final receipts."""
import argparse
from pathlib import Path

from .storage import ENV, digest, read, require, sha256, verified, write


def prepare(base, evidence, out):
    plan = read(evidence / "stage_a_plan.json")
    old = read(evidence / "models.json")["models"]
    models = [r for r in old if r["environment"] == ENV and
              r["method"] in ("GENTLE", "Ours-local", "Ours-global")]
    for method, repo, run_path in (
        ("CORRO", "CORRO-native-v2", "runs/expert-td3bc/cheetah-vel/20261117-163034/formal"),
        ("UNICORN", "UNICORN-ss-td3-bc", "runs/td3-bc/expert/cheetah-vel/formal_20261119_113014"),
    ):
        root = base / repo
        unicorn = method == "UNICORN"
        plan["sources"][method] = str(root)
        plan["source_files"] = [r for r in plan["source_files"] if root not in Path(r["path"]).parents]
        files = {}
        for seed in range(4):
            run = root / run_path / ("seed%d" % seed)
            config = run / "resolved_config.json"
            cfg = read(config)
            final = read(run / ("final.json" if unicorn else "final_checkpoint.json"))
            identity = final["identity"]
            require(final["checkpoint_id"] == "final" and final["completed_native_plan"] is True and
                    identity["config_hash"] == digest(cfg), "Incomplete run or configuration mismatch: "+str(run))
            require((identity["training_seed"] if unicorn else cfg["seed"]) == seed, "Seed mismatch")
            require(("td3_bc" in cfg if unicorn else cfg.get("policy_backend") == "gentle_td3bc"),
                    "Unexpected policy backend: "+str(run))
            fingerprints = read(run / ("source_fingerprints.json" if unicorn else "implementation_sources.json"))
            hashes = fingerprints["files"] if unicorn else fingerprints
            require(digest(hashes) == identity["source_hash" if unicorn else "implementation_hash"],
                    "Source receipt mismatch: "+str(run))
            for name, h in hashes.items():
                path = (root / name).resolve()
                require(root in path.parents and files.setdefault(str(path), h) == h, "Conflicting sources")
            checkpoint = run / final["checkpoint_file" if unicorn else "file"]
            ref = dict(path=str(checkpoint), sha256=final["checkpoint_hash" if unicorn else "sha256"])
            verified(ref)
            models.append(dict(method=method, adapter_kind="UNICORN-SS" if unicorn else method,
                               environment=ENV, training_seed=seed, source_root=str(root), run_directory=str(run),
                               final_iteration_zero_based=final["iteration"]-1 if unicorn else final["final_iteration"],
                               configuration=cfg, config_file=dict(path=str(config), sha256=sha256(config)),
                               checkpoint_files=[ref], training_source_hashes=hashes))
        for path, h in files.items():
            ref = dict(path=path, sha256=h)
            verified(ref)
            plan["source_files"].append(ref)
    write(out / "models.json", dict(models=models))
    write(out / "stage_a_plan.json", plan)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("/root/tievnas2/YinCH"))
    p.add_argument("--evidence", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    prepare(args.base.resolve(), args.evidence, args.out)
