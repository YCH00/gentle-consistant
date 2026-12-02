"""Server coordinator. Workers isolate colliding native rlkit namespaces."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

from .bank import BLOCKS, build, check_bank, seed_book, sources
from .resources import load_spec, model_inputs, register, shared_inputs
from .storage import ENV, STYLES, budget, digest, read, require, verified, write


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("register", "audit", "all", "bank", "model", "report", "probe"):
        p = sub.add_parser(command)
        p.add_argument("--out", required=True, type=Path, help="dedicated run directory")
        if command == "register":
            p.add_argument(
                "--evidence",
                required=True,
                help="server v3 locator directory containing stage_a_plan.json and models.json",
            )
            p.add_argument("--models", type=Path, help="current release model index (same schema)")
            p.add_argument("--plan", type=Path, help="current release resource plan (same schema)")
            p.add_argument("--release", required=True, help="main-table release/selection record")
            p.add_argument(
                "--exposure",
                required=True,
                help="training and model selection exposure to the diagnostic tasks",
            )
            p.add_argument("--methods", nargs="+", required=True)
            p.add_argument(
                "--source-mode", choices=["auto", "sac", "offline_action_replay"], default="auto"
            )
            p.add_argument("--data", help="original goal_idx*/ data root")
            p.add_argument("--donor-step", type=int, default=1000000)
        elif command in ("model", "bank", "probe"):
            if command != "probe":
                p.add_argument(
                    "--mode",
                    required=True,
                    choices=(list(BLOCKS) + ["probe"] if command == "bank" else ["smoke", "formal"]),
                )
            if command != "bank":
                p.add_argument("--method", required=True)
                p.add_argument("--seed", type=int, required=True, choices=range(4))
            if command == "model":
                p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def make_env(spec):
    from .backend import make_environment
    from .physics import backend_info, trajectory
    import numpy as np

    shared = spec["plan"]["shared"][ENV]
    task = read(verified(shared["task_manifest.json"]))
    require(
        task == shared["task_payload"]
        and read(verified(shared["preparation_provenance.json"])) == shared["preparation_payload"],
        "Environment task or export provenance mismatch",
    )
    env, backend = make_environment(spec["plan"], ENV)
    try:
        info = backend_info(env, backend)
        require(
            env.tasks == task["tasks"]
            and info["dt"] > 0
            and info["low"] == spec["plan"]["shared"][ENV]["preparation_payload"]["action_low"]
            and info["high"] == spec["plan"]["shared"][ENV]["preparation_payload"]["action_high"],
            "Task/actuator contract differs",
        )
        # Dedicated environment audit stream, independent of all analysis resets.
        g = task["train_tasks"][0]
        _, trace = trajectory(
            env,
            g,
            task["tasks"][g]["velocity"],
            seed_book(spec, "audit")("backend_reset"),
            lambda obs, t: np.zeros(info["action_dim"]),
        )
        require(trace["episode_end"][-1, 0] == 1, "Backend step audit failed")
        return env, backend
    except BaseException:
        env.close()
        raise


def seed_audit(root, spec, probe=False):
    mapping = {}

    def merge(book):
        for n, key in book.mapping.items():
            require(mapping.setdefault(n, key) == key, "Global seed collision: " + str(key))

    selection = seed_book(spec, "selection")
    for b in STYLES:
        selection("source_selection", b)
    merge(selection)
    audit_book = seed_book(spec, "audit")
    audit_book("backend_reset")
    merge(audit_book)
    for mode, blocks in BLOCKS.items():
        book = seed_book(spec, mode)
        for k in range(blocks):
            book("context_reset", k)
            for b in STYLES:
                book("donor_action", b, k)
            if mode == "calibration":
                continue
            for l in range(budget(mode)[1]):
                book("eval_reset", k, l)
                book("eval_action", k, l)
            for entry in spec["models"]:
                prefix = (entry["method"], entry["training_seed"], k)
                if mode == "smoke":
                    book("representation", *prefix, -2)
                    book("prior_clear", *prefix, -2)
                book("representation", *prefix, -1)
                book("prior_clear", *prefix, -1)
                for l in range(budget(mode)[1]):
                    book("posterior", *prefix, l)
                    book("prior_clear", *prefix, l)
        merge(book)
    if probe:
        book = seed_book(spec, "probe")
        for k in range(20):
            book("context_reset", k)
            for b in STYLES:
                book("donor_action", b, k)
            for entry in spec["models"]:
                prefix = (entry["method"], entry["training_seed"], k, -1)
                book("representation", *prefix)
                book("prior_clear", *prefix)
        merge(book)
    write(root / ("probe/seed_map.json" if probe else "seed_map.json"), mapping)


def audit(root, spec):
    from .physics import backend_info

    result = dict(registration=digest(spec), models=[], shared={}, ready=True)
    shared = spec["plan"]["shared"][ENV]
    for name in ("task_manifest.json", "dataset_manifest.json", "preparation_provenance.json"):
        try:
            verified(shared[name])
            result["shared"][name] = dict(status="verified", **shared[name])
        except Exception as exc:
            result["shared"][name] = dict(status="blocked", reason=str(exc))
            result["ready"] = False
    try:
        seed_audit(root, spec)
        tasks, dataset = shared_inputs(spec)
        choice = sources(spec, tasks, dataset)
        for donor in choice["donors"].values():
            if donor["mode"] == "offline_action_replay":
                for phase in BLOCKS:
                    for ref in donor[phase]:
                        verified(ref)
        write(root / "donors.json", choice)
        result["shared"]["donors"] = dict(
            status="verified", source={b: v["mode"] for b, v in choice["donors"].items()}
        )
    except Exception as exc:
        result["shared"]["donors"] = dict(status="blocked", reason=str(exc))
        result["ready"] = False
    try:
        env, receipt = make_env(spec)
        try:
            result["shared"]["backend"] = dict(status="ready", backend=backend_info(env, receipt))
        finally:
            env.close()
    except Exception as exc:
        result["shared"]["backend"] = dict(status="blocked", reason=str(exc))
        result["ready"] = False
    for entry in spec["models"]:
        row = {k: entry[k] for k in ("method", "training_seed")}
        try:
            _, inputs = model_inputs(spec, entry)
            row.update(status="files_verified", checkpoint_hash=inputs["checkpoint_hash"])
        except Exception as exc:
            row.update(status="blocked", reason=str(exc))
        result["models"].append(row)
    write(root / "audit.json", result, replace=True)
    return result


def system_record():
    def git(*args):
        proc = subprocess.run(
            ["git", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True
        )
        return proc.stdout.strip() if proc.returncode == 0 else proc.stderr.strip()

    versions = {}
    for name in ("numpy", "torch", "gym", "mujoco-py", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(
        python=sys.version,
        versions=versions,
        git_commit=git("rev-parse", "HEAD"),
        git_diff=git("diff", "--stat", "HEAD"),
        git_status=git("status", "--short"),
    )


def all_stages(root, spec):
    status = dict(audit=audit(root, spec), stages={}, models={}, complete=False)

    def save():
        write(root / "STATUS.json", status, replace=True)

    def job(command, *args):
        cmd = [sys.executable, "-m", "encoder_crossover", command, "--out", str(root), *map(str, args)]
        print(" ".join(cmd), flush=True)
        return subprocess.run(cmd).returncode == 0

    save()
    if not status["audit"]["ready"]:
        return False
    for mode in BLOCKS:
        ok = job("bank", "--mode", mode)
        status["stages"][mode + "_bank"] = "complete" if ok else "failed (see commands/)"
        save()
        if not ok:
            return False
        if mode == "calibration":
            continue
        for row in status["audit"]["models"]:
            method, seed = row["method"], row["training_seed"]
            slot = status["models"].setdefault(method + "/seed" + str(seed), {})
            if row["status"] != "files_verified":
                slot[mode] = row["reason"]
            elif mode == "formal" and slot.get("smoke") != "complete":
                slot[mode] = "blocked by model smoke"
            else:
                ok = job("model", "--mode", mode, "--method", method, "--seed", seed)
                slot[mode] = "complete" if ok else "failed (see commands/)"
            save()
    ok = job("report")
    status["stages"]["report"] = (
        "complete" if ok else "partial or failed (see paper/coverage.json and commands/)"
    )
    status["complete"] = ok and all(slot.get("formal") == "complete" for slot in status["models"].values())
    save()
    return status["complete"]


def execute(args):
    root = args.out
    if args.command == "register":
        register(args)
        return True
    spec = load_spec(root)
    if args.command == "audit":
        status = audit(root, spec)
        print(status["shared"])
        print("Resource coverage:", root / "audit.json")
        return status["ready"] and all(r["status"] == "files_verified" for r in status["models"])
    if args.command == "all":
        return all_stages(root, spec)
    if args.command == "report":
        from .analysis import publish

        return all(r["status"] == "complete" for r in publish(root, spec))
    if args.command == "probe":
        from .readout import run_probe

        entry = next(
            r for r in spec["models"] if (r["method"], r["training_seed"]) == (args.method, args.seed)
        )
        run_probe(root, spec, entry)
        return True
    if args.command == "bank" and args.mode == "probe":
        check_bank(root, "formal")
        seed_audit(root, spec, probe=True)
    env, backend = make_env(spec)
    try:
        if args.command == "bank":
            build(root, spec, args.mode, env, backend)
        else:
            from .evaluate import run

            entry = next(
                r for r in spec["models"] if (r["method"], r["training_seed"]) == (args.method, args.seed)
            )
            run(root, spec, args.mode, entry, env, backend, device=args.device)
    finally:
        env.close()
    return True


def main():
    args = cli()
    args.out = args.out.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record = dict(
        command=[sys.executable, "-m", "encoder_crossover", *sys.argv[1:]],
        started_utc=stamp,
        **system_record(),
    )
    started = time.monotonic()
    try:
        ok = execute(args)
        record["status"] = "complete" if ok else "incomplete"
        return 0 if ok else 2
    except Exception:
        record.update(status="failed", reason=traceback.format_exc())
        print(record["reason"], file=sys.stderr)
        return 1
    finally:
        record["seconds"] = time.monotonic() - started
        write(
            args.out / "commands" / (stamp + "-" + args.command + "-" + uuid.uuid4().hex + ".json"), record
        )


if __name__ == "__main__":
    sys.exit(main())
