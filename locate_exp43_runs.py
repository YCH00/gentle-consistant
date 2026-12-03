"""Read-only server inventory for the first Cheetah-Vel table. Uses only Python's standard library."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


RESULT_ROOTS = {
    "CORRO": "CORRO-native-v2/runs/expert-td3bc/cheetah-vel",
    "UNICORN": "UNICORN-ss-td3-bc/runs/td3-bc/expert/cheetah-vel",
}


def check_td3bc(base):
    """Inventory checkpoint candidates; release selection and native loading happen separately."""
    complete = True
    for method, relative in RESULT_ROOTS.items():
        root = base / relative
        counts = {i: {"config": 0, "weight": 0} for i in range(4)}
        errors = []
        if not root.is_dir():
            errors.append("missing root")
        for directory, _, names in os.walk(root, onerror=lambda e: errors.append(str(e))):
            for name in sorted(names):
                path = Path(directory) / name
                suffix = path.suffix.lower()
                if suffix in {".pt", ".pth", ".ckpt", ".pkl"}:
                    kind = "weight"
                elif suffix in {".json", ".yaml", ".yml"}:
                    kind = "config"
                else:
                    continue
                rel = path.relative_to(root)
                ids = set(re.findall(r"(?i)(?:^|[^a-z0-9])seed[=_-]?(\d+)(?![a-z0-9])", rel.as_posix()))
                if not ids and rel.parts[0] in {"0", "1", "2", "3"}:
                    ids.add(rel.parts[0])
                seed = int(next(iter(ids))) if len(ids) == 1 else None
                try:
                    size = path.stat().st_size
                    if not size:
                        raise ValueError("empty file")
                    sha = checksum(path)
                except (OSError, ValueError) as e:
                    errors.append(f"{path}: {e}")
                    continue
                print(json.dumps(dict(method=method, seed=seed, kind=kind, path=str(path),
                                      bytes=size, sha256=sha)))
                if seed in counts:
                    counts[seed][kind] += 1
        print(json.dumps(dict(method=method, root=str(root), seed_candidates=counts, errors=errors)))
        complete &= not errors and all(v["weight"] > 0 for v in counts.values())
    return 0 if complete else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("/root/tievnas2/YinCH"))
    parser.add_argument("--models", type=Path, help="Optional historical models.json for hash matching")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="Additional result roots")
    parser.add_argument("--verify-td3bc", action="store_true",
                        help="Hash candidates under the two confirmed TD3-BC result directories only")
    args = parser.parse_args()
    if args.verify_td3bc:
        return check_td3bc(args.base)
    roots = ["GENTLE-consistant", *RESULT_ROOTS.values()]
    methods = {"Ours-local", "Ours-global", "GENTLE"}
    historical = args.models or args.base/"shift-diagnostics-v3/smoke/A-20261103T011150Z-15243/models.json"
    entries = json.loads(historical.read_text())["models"] if historical.is_file() else []
    for m in entries:
        if m["environment"] != "cheetah-vel" or m["method"] not in methods:
            continue
        refs = [m["config_file"], *m["checkpoint_files"]]
        verified = all(Path(r["path"]).is_file() and checksum(Path(r["path"])) == r["sha256"] for r in refs)
        print("HISTORY", m["method"], m["training_seed"], "hash_match" if verified else "missing_or_changed",
              m["run_directory"], sep="\t")
    for root in [*(args.base/name for name in roots), *args.extra]:
        print("ROOT", root, "present" if root.is_dir() else "missing", sep="\t")
        for directory, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in {".git", "__pycache__", ".venv", "wandb"})
            path = Path(directory)
            configs = sorted(f for f in files if f.endswith((".json",".yaml",".yml")) and
                             any(s in f.lower() for s in ("config","variant","args","param")))
            weights = sorted(f for f in files if f.lower().endswith((".pt",".pth",".ckpt",".pkl")))
            named = bool(re.search(r"(cheetah|halfcheetah)[\W_]*vel",str(path),re.I))
            matched = []
            for name in configs:
                f = path/name
                if f.stat().st_size < 2_000_000 and re.search(r"(cheetah|halfcheetah)[\W_]*vel",
                        f.read_text(encoding="utf-8",errors="replace"),re.I):
                    matched.append(name)
            if matched or (named and (configs or weights)) or (weights and "unicorn" in str(root).lower()):
                preferred = [f for f in weights if re.search(r"499|final|last|best",f,re.I)]
                print("CANDIDATE", path, "configs="+",".join(configs), "weights="+",".join(
                    preferred[:12] or weights[:6]), "total_weights="+str(len(weights)),sep="\t")
    if not entries:
        print("Historical index unavailable; only candidate locations were checked.")


if __name__ == "__main__":
    raise SystemExit(main())
