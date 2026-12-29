"""Queue Hermite runs, one training process per visible GPU. Python 3.7+."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
GROUPS = {
    "46": "46_hermite_targeted",
    "46b": "46b_hermite_bc",
    "47": "47_hermite_mixed_behavior",
    "48": "48_hermite_constrained",
}


def jobs(groups, seeds):
    for group in groups:
        directory = ROOT / "configs" / GROUPS[group]
        paths = sorted(directory.glob("*-hermite.json"))
        if not paths:
            raise FileNotFoundError(directory)
        for path in paths:
            cfg = json.loads(path.read_text(encoding="utf-8"))
            if cfg["exp_name"] != directory.name or path.name != cfg["env_name"] + "-hermite.json":
                raise ValueError("Config name mismatch in " + str(path))
            for seed in seeds:
                log = ROOT / "logs" / cfg["env_name"].replace("_", "-") / "gentle"
                yield path.relative_to(ROOT).as_posix(), seed, log / ("seed%d" % seed) / directory.name


def run_queue(gpu, queue, dry_run):
    # Set visibility before importing PyTorch in the child. The legacy entry point
    # also sets CUDA_VISIBLE_DEVICES from --gpu, so pass the same physical ID.
    child_env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    failures = []
    for config, seed, log in queue:
        cmd = [sys.executable, "train_gentle.py", config, "--gpu", str(gpu), "--seed_list", str(seed)]
        if dry_run:
            print("SKIP" if log.exists() else "RUN", *cmd)
            continue
        # Reserve the actual logger directory atomically, including across separate launches.
        try:
            log.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            print("SKIP existing directory (possibly incomplete)", log, flush=True)
            continue
        print("RUN", *cmd, flush=True)
        with (log / "console.log").open("x", encoding="utf-8") as out:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT,
                                  env=child_env)
        if proc.returncode:
            print("FAILED", log / "console.log", flush=True)
            failures.append(log)
        else:
            print("DONE", log, flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=["47", "48"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--gpus", nargs="+", type=int, required=True,
                        help="GPU indices after CUDA_VISIBLE_DEVICES filtering")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without creating logs")
    args = parser.parse_args()
    for values in (args.groups, args.seeds, args.gpus):
        if len(set(values)) != len(values):
            parser.error("Duplicate groups, seeds or GPU indices")
    if min(args.seeds + args.gpus) < 0:
        parser.error("Seeds and GPU indices must be non-negative")
    queue = list(jobs(args.groups, args.seeds))
    if not args.dry_run:
        import torch
        if max(args.gpus) >= torch.cuda.device_count():
            parser.error("Requested GPU is not visible to PyTorch")
    cards = args.gpus
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        visible = [v.strip() for v in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
        if max(cards) >= len(visible) or not all(visible[i].isdigit() for i in cards):
            parser.error("Use visible GPU indices and a numeric CUDA_VISIBLE_DEVICES list")
        cards = [int(visible[i]) for i in cards]
        if len(set(cards)) != len(cards):
            parser.error("CUDA_VISIBLE_DEVICES assigns the same GPU twice")
    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        workers = [pool.submit(run_queue, gpu, queue[i::len(cards)], args.dry_run)
                   for i, gpu in enumerate(cards)]
        failed = [path for worker in workers for path in worker.result()]
    if failed:
        raise SystemExit("%d run(s) failed. Inspect console.log in each failed directory." % len(failed))


if __name__ == "__main__":
    main()
