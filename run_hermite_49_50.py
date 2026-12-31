"""Run from the GENTLE-consistant root with Python 3.7+ and the existing training environment."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"
PLAN = CONFIGS / "queues" / "hermite_49_50.json"
HOP, WALK = "hopper-rand-params", "walker-rand-params"


def report(*parts):
    print(time.strftime("%m-%d %H:%M:%S"), *parts, flush=True)


def jobs(plan=PLAN):
    for entry in json.loads(plan.read_text(encoding="utf-8")):
        path = CONFIGS / entry["config"]
        cfg = json.loads(path.read_text(encoding="utf-8"))
        env, group = cfg["env_name"], cfg["exp_name"]
        if path != CONFIGS / group / (env + "-hermite.json"):
            raise ValueError("Config name mismatch: " + str(path))
        for seed in entry["seeds"]:
            if type(seed) is not int or seed < 0:
                raise ValueError("Invalid seed in " + str(plan))
            log = ROOT / "logs" / env / "gentle" / ("seed%d" % seed) / group
            yield path, cfg, seed, log


def child_env(env, gpu):
    version = "131" if env in (HOP, WALK) else "150"
    home = Path.home() / ".mujoco"
    current = Path(os.environ.get("MUJOCO_PY_MJPRO_PATH") or home / "mjpro150")
    default = current if current.name == "mjpro" + version else current.parent / ("mjpro" + version)
    if not default.is_dir():
        default = home / ("mjpro" + version)
    mj = Path(os.environ.get("MJPRO_" + version, str(default))).expanduser()
    if not mj.is_dir() or not (mj / "bin").is_dir():
        raise FileNotFoundError("Set MJPRO_%s to the installed directory, missing %s/bin" % (version, mj))
    if (mj.name == "mjpro131") != (version == "131"):
        raise ValueError("rlkit selects Hopper/Walker only for a folder named mjpro131")
    paths = [p for p in os.getenv("LD_LIBRARY_PATH", "").split(os.pathsep)
             if p and not (Path(p).name == "bin" and
                           Path(p).parent.name in ("mjpro131", "mjpro150", "mjpro", current.name))]
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VERSION_NUM=version,
                MUJOCO_PY_MJPRO_PATH=str(mj),
                MUJOCO_PY_MJKEY_PATH=os.getenv("MUJOCO_PY_MJKEY_PATH") or str(home / "mjkey.txt"),
                LD_LIBRARY_PATH=os.pathsep.join([str(mj / "bin")] + paths))


def check_inputs(cfg, seed):
    env = cfg["env_name"]
    data = Path(cfg["algo_params"]["data_dir"])
    if not data.is_dir():
        raise FileNotFoundError(data)
    sub = "expert_seed%d" % seed
    pre = ROOT / "encoder_decoder" / env / sub
    # The trainer otherwise silently uses random initialization if both are absent.
    for model in ("encoder", "decoder"):
        if not any((pre / (prefix + model + ".pth")).is_file() for prefix in ("context_", "")):
            raise FileNotFoundError("Missing pretrained %s in %s" % (model, pre))
    for i in range(cfg["n_train_tasks"]):
        path = ROOT / "dynamics" / env / sub / ("task%d_dynamics.pth" % i)
        if not path.is_file():
            raise FileNotFoundError(path)


def complete(log):
    try:
        variant = json.loads((log / "variant.json").read_text(encoding="utf-8"))
        epochs = variant["algo_params"]["num_iterations"]
        with (log / "progress.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != epochs or not (log / ("policy_itr_%d.pth" % (epochs - 1))).is_file():
            return False
        return all(int(row["Epoch"]) == i and
                   all(math.isfinite(float(row["AverageReturn_all_test_tasks" + tail]))
                       for tail in ("", "_expl")) for i, row in enumerate(rows))
    except (OSError, csv.Error, KeyError, TypeError, ValueError):
        return False


def run_one(preset, cfg, seed, log, gpu):
    name = log.relative_to(ROOT)
    if log.exists():
        ok = complete(log)
        report("SKIP complete" if ok else "SKIP existing/incomplete; inspect", name)
        return ok
    if json.loads(preset.read_text(encoding="utf-8")) != cfg:
        raise ValueError("Preset changed since queue start: " + str(preset))
    check_inputs(cfg, seed)
    env = child_env(cfg["env_name"], gpu)
    # Atomic reservation prevents a second queue from overwriting active output.
    log.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, "-u", "train_gentle.py", preset.relative_to(ROOT).as_posix(),
           "--gpu", str(gpu), "--seed_list", str(seed)]
    report("RUN", name, "GPU", gpu, "MuJoCo", env["VERSION_NUM"])
    with (log / "console.log").open("x", encoding="utf-8") as output:
        code = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=output, stderr=subprocess.STDOUT)
    ok = code == 0 and complete(log)
    report("DONE" if ok else "FAILED (see console.log)", name, "exit", code)
    return ok


def worker(queue, gpu):
    failures = []
    while True:
        try:
            preset, cfg, seed, log = queue.get_nowait()
        except Empty:
            return failures
        try:
            if run_one(preset, cfg, seed, log, gpu):
                continue
        except (OSError, ValueError) as exc:
            report("ERROR", log, exc)
        failures.append(log)


def main(plan=PLAN):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(6)),
                        help="GPU indices within the current CUDA visibility mask")
    parser.add_argument("--dry-run", action="store_true", help="Show jobs without CUDA or writes")
    args = parser.parse_args()
    if not (ROOT / "train_gentle.py").is_file():
        parser.error("Run from the repository root containing train_gentle.py")
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("Use distinct nonnegative GPU indices")
    cards = args.gpus
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        visible = [v.strip() for v in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
        if max(cards) >= len(visible) or not all(visible[i].isdigit() for i in cards):
            parser.error("Check GPU indices and numeric CUDA_VISIBLE_DEVICES")
        cards = [int(visible[i]) for i in cards]
        if len(set(cards)) != len(cards):
            parser.error("CUDA_VISIBLE_DEVICES contains duplicate GPUs")
    tasks = list(jobs(plan))
    if len({log for _, _, _, log in tasks}) != len(tasks):
        parser.error("Duplicate run directory")
    report("Jobs", len(tasks), "GPU IDs", cards)
    if args.dry_run:
        for preset, cfg, seed, log in tasks:
            print("EXISTS" if log.exists() else "PLAN", preset.relative_to(ROOT).as_posix(), "--seed_list", seed,
                  "mjpro131" if cfg["env_name"] in (HOP, WALK) else "mjpro150")
        return
    import torch
    if max(args.gpus) >= torch.cuda.device_count():
        parser.error("Requested GPU index exceeds the number of visible GPUs")
    queue = Queue()
    for task in tasks:
        queue.put(task)
    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        threads = [pool.submit(worker, queue, gpu) for gpu in cards]
        failed = [path for thread in threads for path in thread.result()]
    if failed:
        for path in failed:
            report("CHECK", path)
        raise SystemExit("%d failed, blocked or incomplete runs; existing logs preserved" % len(failed))
    report("All", len(tasks), "runs complete")


if __name__ == "__main__":
    main()
