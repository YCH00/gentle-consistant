"""Linux server scheduler for the frozen-model experiment through formal rollouts."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .resources import load_spec, source_hashes
from .storage import digest, read, require, write


def dispatch(slots, devices, affinity, job, record):
    """Give each free device an eligible slot. Continue other slots after a failure."""
    pending = list(slots)
    free = dict(devices)
    running = {}
    passed = []
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        while pending or running:
            for gpu, model in list(free.items()):
                slot = next((s for s in pending if affinity.get(s, model) == model), None)
                if slot is None:
                    continue
                pending.remove(slot)
                del free[gpu]
                record(slot, gpu, "running")
                running[pool.submit(job, slot, gpu)] = (slot, gpu)
            if not running:
                for slot in pending:
                    record(slot, None, "no compatible GPU for existing binding")
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                slot, gpu = running.pop(future)
                free[gpu] = devices[gpu]
                if future.result() == 0:
                    affinity[slot] = devices[gpu]
                    passed.append(slot)
                    record(slot, gpu, "complete")
                else:
                    record(slot, gpu, "failed")
    return passed


def schedule(root, previous, gpus):
    if previous:
        spec = read(previous / "registration.json")
        require(digest(spec) == read(previous / "registration_hash.json"), "Previous registration changed")
        tasks = read(previous / "tasks.json")
        require(tasks["payload"] == spec["plan"]["shared"]["cheetah-vel"]["task_payload"], "Task mismatch")
        for name, obj in [("registration", spec), ("registration_hash", digest(spec)), ("tasks", tasks),
                          ("implementation", source_hashes())]:
            write(root / (name + ".json"), obj)
    spec = load_spec(root)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
    probe = "import torch,json; print(json.dumps([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))"
    names = json.loads(subprocess.check_output([sys.executable, "-c", probe], text=True,
                       env=dict(env, CUDA_VISIBLE_DEVICES=",".join(gpus))))
    require(len(names) == len(gpus), "Requested GPUs are not all visible to PyTorch")
    devices = dict(zip(gpus, names))
    logs = root / "scheduler_logs"
    logs.mkdir(exist_ok=True)
    status = dict(devices=devices, complete=False, stages={}, models={})
    def save():
        write(root / "scheduler_status.json", status, replace=True)
    def launch(label, args, gpu=""):
        log = logs / (label + ".log")
        cmd = [sys.executable, "-m", "encoder_crossover", *args, "--out", str(root)]
        with log.open("a", encoding="utf-8") as f:
            print(time.strftime("%F %T"), cmd, "CUDA_VISIBLE_DEVICES="+gpu, file=f, flush=True)
            return subprocess.run(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=gpu),
                                  stdout=f, stderr=subprocess.STDOUT).returncode
    def bank(mode):
        rc = launch("bank-"+mode, ["bank", "--mode", mode])
        status["stages"][mode+"_bank"] = rc
        save()
        require(rc == 0, "Bank failed: " + str(logs / ("bank-"+mode+".log")))
    save()
    rc = launch("audit", ["audit"])
    require(rc in (0, 2), "Audit failed: see scheduler_logs/audit.log")
    audit = read(root / "audit.json")
    status["stages"]["audit"] = rc
    slots = []
    for row in audit["models"]:
        slot = (row["method"], row["training_seed"])
        status["models"]["%s/seed%d" % slot] = {"audit": row}
        if row["status"] == "files_verified":
            slots.append(slot)
    save()
    require(audit["ready"] and slots, "Check shared resources and release runs in audit.json")
    bank("calibration")
    bank("smoke")
    affinity = {}
    for mode in ("smoke", "formal"):
        if mode == "formal":
            require(slots, "No model passed smoke")
            bank("formal")
        for method, seed in slots:
            path = root / mode / "models" / method / ("seed%d" % seed) / "binding.json"
            if path.is_file():
                affinity[method, seed] = read(path)["inference"].get("gpu")
        def record(slot, gpu, state):
            status["models"]["%s/seed%d" % slot][mode] = dict(gpu=gpu, status=state)
            print(mode, slot, gpu, state, flush=True)
            save()
        def job(slot, gpu):
            method, seed = slot
            return launch("%s-%s-seed%d" % (mode, method, seed),
                          ["model", "--mode", mode, "--method", method, "--seed", str(seed), "--device", "cuda"], gpu)
        slots = dispatch(slots, devices, affinity, job, record)
    status["complete"] = len(slots) == len(spec["models"])
    save()
    return 0 if status["complete"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--from-run", type=Path, help="Reuse an existing registration in a new GPU run")
    parser.add_argument("--gpus", nargs="+", default=list("012345"))
    args = parser.parse_args()
    import fcntl
    require(len(set(args.gpus)) == len(args.gpus) and all(x.isdigit() for x in args.gpus), "Invalid GPU IDs")
    root = args.out.resolve()
    require(not args.from_run or args.from_run.resolve() != root, "Choose a separate GPU output directory")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return schedule(root, args.from_run, args.gpus)


if __name__ == "__main__":
    sys.exit(main())
