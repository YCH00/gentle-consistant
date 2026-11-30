"""Optional seen-only task-held-out ridge selection on frozen representations."""
import numpy as np

from .bank import check_bank, raw_context, seed_book
from .storage import ENV, STYLES, arrays_hash, digest, pack, read, require, sha256, unpack, write


def fit(x, y, penalty):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0.0] = 1.0
    inputs = (x - mean) / scale
    intercept = float(y.mean())
    coef = np.linalg.solve(
        inputs.T @ inputs + penalty * np.eye(inputs.shape[1]), inputs.T @ (y - intercept)
    )
    return mean, scale, coef, intercept


def predict(model, x):
    mean, scale, coef, intercept = model
    return ((x - mean) / scale) @ coef + intercept


def select(x, y, task):
    scores = {}
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        errors = []
        for g in sorted(set(task)):
            held = task == g
            pred = predict(fit(x[~held], y[~held], alpha), x[held])
            errors.append(np.mean(abs(pred - y[held])))
        scores[alpha] = float(np.mean(errors))
    best = min(scores, key=lambda a: (scores[a], -a))
    return fit(x, y, best), best, scores


def run_probe(root, spec, entry):
    from .native_common import isolated_rng, load_stats, weights_hash
    from .adapters import NativeAdapter
    from .evaluate import infer
    from .resources import model_inputs

    bank = check_bank(root, "probe")
    formal_bank = check_bank(root, "formal")
    folder = root / "probe" / "bank"
    method, seed = entry["method"], entry["training_seed"]
    sub = "{}/seed{}".format(method, seed)
    formal = root / "formal" / "models" / sub
    out = root / "probe" / "models" / sub
    accepted = read(formal / "complete.json")
    file, inputs = model_inputs(spec, entry)
    require(
        accepted["inputs"] == inputs
        and accepted["bank"] == formal_bank["index_hash"]
        and accepted["registration"] == digest(spec),
        "Probe needs the matching full core run",
    )
    backend = accepted["backend"]
    with isolated_rng(0):
        adapter = NativeAdapter(
            entry,
            spec["plan"]["shared"][ENV],
            backend["obs_dim"],
            backend["action_dim"],
            stats=load_stats(file) if file else None,
        )
    require(weights_hash(adapter.modules) == accepted["weights"], "Probe model differs")
    labels = read(root / "tasks.json")["payload"]
    target = np.array([t["velocity"] for t in labels["tasks"]])
    book = seed_book(spec, "probe")
    seen, unseen = {}, {}
    for tape in bank["entries"]:
        _, arrays = unpack(folder / tape["file"])
        for g in labels["train_tasks"]:
            k, b = tape["k"], tape["b"]
            raw = raw_context(arrays, g)
            h = arrays_hash(raw)
            require(h == tape["contexts"][str(g)], "Seen context changed")
            z = infer(adapter, raw, book, entry, k, -1, True)
            seen[g, b, k] = z[0]
            pack(
                out / "embeddings" / ("%02d-%s-%02d.npz" % (g, b, k)),
                dict(
                    task=g, b=b, k=k, context_hash=h, bank=bank["index_hash"], weights=accepted["weights"]
                ),
                dict(z_repr=z),
            )
    for name, expected in accepted["embedding_files"].items():
        path = formal / "embeddings" / name
        require(sha256(path) == expected, "Unseen embedding changed")
        m, a = unpack(path)
        unseen[m["context_goal_id"], m["b"], m["k"]] = a["z_repr"][0]
    require(
        len(unseen) == len(seen) == 400 and weights_hash(adapter.modules) == accepted["weights"],
        "Incomplete probe bank",
    )
    report = []
    for src in STYLES:
        train = [(key, z) for key, z in sorted(seen.items()) if key[1] == src]
        ids = np.array([key[0] for key, z in train])
        model, alpha, cv = select(np.array([z for key, z in train], dtype="float64"), target[ids], ids)
        for dst in STYLES:
            by_task = {}
            for g in labels["eval_tasks"]:
                x = np.array([unseen[g, dst, k] for k in range(20)], dtype="float64")
                by_task[g] = predict(model, x)
            task_mae = {g: float(np.mean(abs(pred - target[g]))) for g, pred in by_task.items()}
            report.append(
                dict(
                    train_style=src,
                    test_style=dst,
                    alpha=alpha,
                    seen_task_held_out_mae=cv,
                    coefficients=[np.asarray(v).tolist() for v in model],
                    task_mae=task_mae,
                    mae=float(np.mean(list(task_mae.values()))),
                    median_baseline_mae=float(
                        np.mean(
                            abs(target[labels["eval_tasks"]] - np.median(target[labels["train_tasks"]]))
                        )
                    ),
                    paired_prediction_change=[
                        float(np.mean(by_task[h] - by_task[l])) for l, h in formal_bank["pairs"]
                    ],
                    predictions={g: v.tolist() for g, v in by_task.items()},
                )
            )
    write(
        out / "target_readout.json",
        dict(
            method=method,
            seed=seed,
            seen_bank=bank["index_hash"],
            unseen_bank=formal_bank["index_hash"],
            training_tasks=labels["train_tasks"],
            test_tasks=labels["eval_tasks"],
            seed_map=book.mapping,
            results=report,
        ),
    )
