"""Bind the release roster and verify actual files before running inference."""
from pathlib import Path
import re

from .storage import ENV, PROTOCOL, digest, read, require, sha256, task_pairs, verified, write

LEGACY = ("GENTLE", "Ours-local", "Ours-global")
METHODS = LEGACY + ("CORRO", "CSRO", "FOCAL", "UNICORN-SS", "ER-TRL")


def source_hashes():
    return {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def register(args):
    evidence = Path(args.evidence).resolve()
    plan = read(args.plan or evidence / "stage_a_plan.json")
    shared = plan["shared"][ENV]
    index = read(args.models or evidence / "models.json")["models"]
    require(len(set(args.methods)) == len(args.methods), "Duplicate method")
    require(
        all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", m) for m in args.methods),
        "Invalid method directory name",
    )
    entries = []
    for method in args.methods:
        for seed in range(4):
            matches = [
                m
                for m in index
                if (m["method"], m["training_seed"], m["environment"]) == (method, seed, ENV)
            ]
            require(len(matches) < 2, "Ambiguous release model")
            entry = (
                dict(matches[0]) if matches else dict(method=method, environment=ENV, training_seed=seed)
            )
            entry.pop("validation_output", None)
            entry.pop("status", None)
            entries.append(entry)
    legacy = evidence / "banks" / ENV
    spec = dict(
        protocol=PROTOCOL,
        master_seed=5301,
        release=args.release,
        exposure=args.exposure,
        methods=args.methods,
        models=entries,
        plan=dict(
            sources=plan["sources"],
            reference_root=plan["reference_root"],
            shared={ENV: shared},
            source_files=plan["source_files"],
        ),
        data_root=str(Path(args.data or shared["preparation_payload"]["data_dir"]).resolve()),
        source_mode=args.source_mode,
        legacy_rms=str(legacy / "legacy_training_normalizer.npz"),
        legacy_provenance=str(legacy / "normalizer_provenance.json"),
        donor_step=args.donor_step,
    )
    # A register operation never guesses the current release roster from old smoke successes.
    write(args.out / "registration.json", spec)
    write(args.out / "registration_hash.json", digest(spec))
    write(args.out / "implementation.json", source_hashes())
    tasks = shared["task_payload"]
    write(
        args.out / "tasks.json",
        dict(
            payload=tasks,
            pairs=task_pairs(tasks),
            training_range=[
                min(tasks["tasks"][j]["velocity"] for j in tasks["train_tasks"]),
                max(tasks["tasks"][j]["velocity"] for j in tasks["train_tasks"]),
            ],
        ),
    )


def load_spec(root):
    original = read(root / "implementation.json")
    current = source_hashes()
    if original != current:
        receipt = read(root / "unicorn-td3bc-fix.json") if (root / "unicorn-td3bc-fix.json").exists() else {}
        changed = {k for k in original.keys() | current.keys() if original.get(k) != current.get(k)}
        require(changed == {"adapters.py", "resources.py"} and
                receipt.get("original") == original and receipt.get("corrected") == current,
                "Diagnostic source changed outside the registered UNICORN fix")
    spec = read(root / "registration.json")
    require(read(root / "registration_hash.json") == digest(spec), "Registration changed; use a new run ID")
    require(
        read(root / "tasks.json")["payload"] == spec["plan"]["shared"][ENV]["task_payload"],
        "Task list changed",
    )
    return spec


def shared_inputs(spec):
    shared = spec["plan"]["shared"][ENV]
    task = read(verified(shared["task_manifest.json"]))
    require(task == shared["task_payload"], "Task parameters differ from the release manifest")
    dataset = read(verified(shared["dataset_manifest.json"]))
    require(
        dataset["task_manifest_sha256"] == shared["task_manifest.json"]["sha256"]
        and dataset["data_action_coordinates"] == "normalized",
        "Dataset task/action binding differs",
    )
    prep = read(verified(shared["preparation_provenance.json"]))
    require(prep == shared["preparation_payload"], "Environment provenance differs")
    return task, dataset


def model_inputs(spec, entry):
    require("checkpoint_files" in entry, "Missing release run in the registered model index")
    cfg = read(verified(entry["config_file"]))
    require(cfg == entry["configuration"], "Release configuration mismatch")
    require(entry["source_root"] == spec["plan"]["sources"][entry["method"]], "Source root differs")
    for ref in entry["checkpoint_files"]:
        verified(ref)
    root = Path(entry["source_root"])
    source = [ref for ref in spec["plan"]["source_files"] if root in Path(ref["path"]).parents]
    require(source, "Missing release source bindings")
    # Other diagnostics in this checkout can differ. Check native inference source, not audit scripts.
    kind = entry.get("adapter_kind", entry["method"])
    require(kind in METHODS, "Unverified native adapter: " + kind)
    inference_names = {
        "autoencoder.py",
        "agent.py",
        "policies.py",
        "networks.py",
        "modules.py",
        "core.py",
        "distributions.py",
        "pytorch_util.py",
        "normalizer.py",
        "base.py",
        "util.py",
        "serializable.py",
    }
    native = []
    for ref in source:
        relative = Path(ref["path"]).relative_to(root)
        if relative.parts[0] in ("models", "torchkit") or (
            relative.parts[0] == "rlkit"
            and relative.name in inference_names
            and not any(part in relative.parts for part in ("pytorch_sac", "envs", "launchers"))
        ):
            native.append(ref)
    require(native, "Missing inference code fingerprints")
    for ref in native:
        verified(ref)
    stats, prov = None, None
    shared = spec["plan"]["shared"][ENV]
    task_evidence = "checkpoint-bound shared artifacts"
    if kind in LEGACY:
        task = shared["task_payload"]
        require(
            cfg["env_name"] == ENV
            and cfg["env_params"]["n_tasks"] == len(task["tasks"])
            and task["train_tasks"] == list(range(cfg["n_train_tasks"]))
            and task["eval_tasks"]
            == list(range(len(task["tasks"]) - cfg["n_eval_tasks"], len(task["tasks"]))),
            "Legacy training task split differs",
        )
        require(
            len(entry["checkpoint_files"]) == 2
            and all(
                Path(r["path"]).parent.resolve() == Path(entry["config_file"]["path"]).parent.resolve()
                for r in entry["checkpoint_files"]
            ),
            "Legacy encoder and actor must be paired with the same run configuration",
        )
        if "training_task_manifest" in entry:
            saved = read(verified(entry["training_task_manifest"]))
            require(
                all(saved[k] == task[k] for k in ("tasks", "train_tasks", "eval_tasks")),
                "Run-specific training task values differ",
            )
            task_evidence = "run-specific saved training task manifest"
        else:
            task_evidence = "reconstruction from reference sampler; legacy weights contain no task table"
            require(
                root.resolve() == Path(spec["plan"]["reference_root"]).resolve()
                or sha256(root / "rlkit/envs/half_cheetah_vel.py")
                == sha256(Path(spec["plan"]["reference_root"]) / "rlkit/envs/half_cheetah_vel.py"),
                "Legacy training sampler differs; supply run-specific task evidence",
            )
        prov = read(entry.get("normalizer_provenance", spec["legacy_provenance"]))
        stats = verified(
            dict(path=entry.get("normalizer_path", spec["legacy_rms"]), sha256=prov["normalizer_sha256"])
        )
        if prov.get("kind") == "reconstruction_of_original_training_update":
            a = cfg["algo_params"]
            require(
                all(a[k] == v for k, v in prov["training_contract"].items()),
                "Training RMS contract differs",
            )
            rows = read(verified(shared["dataset_manifest.json"]))["files"]
            train = set(shared["task_payload"]["train_tasks"])
            pool = {r["sha256"] for r in rows if r["task_id"] in train}
            order = prov["native_loader_order"]
            require(
                len(order) == len(pool) and {r["sha256"] for r in order} == pool,
                "RMS training files differ",
            )
        else:
            require(
                prov.get("config_sha256") == entry["config_file"]["sha256"], "Saved RMS lacks run binding"
            )
    elif kind == "CSRO" or (kind == "CORRO" and cfg.get("policy_backend") == "gentle_td3bc"):
        stats = verified(shared["observation_normalizer.npz"])
    return stats, dict(
        source_digest=digest(native),
        checkpoint_hash=digest([r["sha256"] for r in entry["checkpoint_files"]]),
        config_hash=entry["config_file"]["sha256"],
        task_manifest_hash=shared["task_manifest.json"]["sha256"],
        dataset_hash=shared["dataset_manifest.json"]["sha256"],
        stats_hash=sha256(stats) if stats else None,
        normalizer_provenance=prov,
        training_task_evidence=task_evidence,
    )
