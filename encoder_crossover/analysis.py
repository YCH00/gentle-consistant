"""Independent reconstruction of paper tables from the formal bank and per-key NPZs."""
import csv
import io
from collections import defaultdict

import numpy as np

from .bank import check_bank, seed_book
from .storage import (
    ENV,
    STYLES,
    array_hash,
    arrays_hash,
    atomic,
    digest,
    read,
    require,
    sha256,
    unpack,
    write,
)


def geometry(z):
    """z has axes [task, style, global block, original latent coordinate]."""
    z = np.asarray(z, dtype=np.float64)
    n, _, k, _ = z.shape
    off = ~np.eye(k, dtype=bool)
    centers = z.mean(axis=2)
    distance = lambda a, b: np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    sep = [float(distance(c, c)[~np.eye(n, dtype=bool)].mean()) for c in centers.transpose(1, 0, 2)]
    tasks = []
    for g, (s, f) in enumerate(z):
        ws, wf, db = [distance(a, b)[off].mean() for a, b in [(s, s), (f, f), (s, f)]]
        d0 = (ws + wf) / 2
        tasks.append(dict(within_slow=ws, within_fast=wf, D0=d0, Dbeh=db, excess=db - d0))
    retrieval = []
    for fold, (train, test) in enumerate(
        [(slice(0, k // 2), slice(k // 2, k)), (slice(k // 2, k), slice(0, k // 2))]
    ):
        for src in range(2):
            c = z[:, src, train].mean(axis=1)
            for dst in range(2):
                for g in range(n):
                    d = distance(z[g, dst, test], c)
                    winners = d == d.min(axis=1, keepdims=True)
                    score = np.mean(winners[:, g] / winners.sum(axis=1))
                    retrieval.append(
                        dict(task_index=g, ref=STYLES[src], query=STYLES[dst], fold=fold, score=score)
                    )
    agg = means(tasks)
    agg.update(
        Ssep_slow=sep[0],
        Ssep_fast=sep[1],
        scaled_excess=float(agg["excess"] / np.mean(sep)) if np.mean(sep) else None,
    )
    for src in STYLES:
        for dst in STYLES:
            agg[src + "_to_" + dst] = float(
                np.mean([r["score"] for r in retrieval if (r["ref"], r["query"]) == (src, dst)])
            )
    agg["cross_retrieval"] = (agg["slow_to_fast"] + agg["fast_to_slow"]) / 2
    return tasks, retrieval, agg


def means(rows):
    return {key: float(np.mean([r[key] for r in rows], dtype=np.float64)) for key in rows[0]}


def contrasts(cells):
    low, high = cells["LL"] - cells["LH"], cells["HH"] - cells["HL"]
    return dict(delta_L=low, delta_H=high, Gmatch=(low + high) / 2)


def table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, lambda f: f.write(buf.getvalue().encode("utf-8")), replace=True)


def audit_quartet(path, base, pair, speeds, dt, embeddings, init_lookup, reset_seed, action_seed, backend):
    meta, data = unpack(path)
    require(
        meta["key"] == base
        and len(meta["rows"]) == 4
        and meta["reset_seed"] == reset_seed
        and meta["action_seed"] == action_seed,
        "Unexpected quartet identity",
    )
    scores, values, seen = {}, {}, set()
    for row in meta["rows"]:
        i, g = row["eval_goal_id"], row["context_goal_id"]
        cell = "LH"[pair.index(i)] + "LH"[pair.index(g)]
        require(
            row["cell"] == cell
            and cell not in seen
            and all(row[k] == v for k, v in base.items())
            and row["status"] == "complete",
            "Duplicate or mislabelled episode",
        )
        seen.add(cell)
        condition, context = embeddings[g, base["b"], base["k"]]
        require(
            row["z_ctrl_hash"] == array_hash(condition[base["l"]]) and row["context_hash"] == context,
            "Episode condition/context binding differs",
        )
        require(
            row["init_hash"] == meta["init_hash"] == init_lookup.setdefault(reset_seed, meta["init_hash"])
            and row["reset_seed"] == reset_seed,
            "Unmatched evaluation initial state",
        )
        trace = {k[3:]: v for k, v in data.items() if k.startswith(cell + "_")}
        v = (trace["x_after"] - trace["x_before"]) / dt
        phys = np.clip(
            backend["low"] + (trace["actions"] + 1.0) * 0.5 * (np.array(backend["high"]) - backend["low"]),
            backend["low"],
            backend["high"],
        )
        require(
            np.array_equal(trace["physical"], phys)
            and np.array_equal(trace["actions"], np.clip(trace["command"], -1.0, 1.0)),
            "Action coordinates differ",
        )
        cost = 0.05 * np.square(phys).sum(axis=1)
        rec = -np.abs(v - speeds[i]) - cost
        require(
            np.allclose(rec, trace["rewards"][:, 0], atol=1e-10, rtol=0)
            and np.array_equal(trace["velocity"], v)
            and np.allclose(cost, trace["cost"], rtol=0, atol=1e-10)
            and row["T"] == len(v) == 200
            and np.array_equal(trace["step"], np.arange(200))
            and np.array_equal(trace["episode_end"][:, 0], np.arange(200) == 199),
            "Invalid physical episode",
        )
        metrics = dict(
            R=float(trace["rewards"].sum()),
            mean_v=float(v.mean()),
            MAE_track=float(abs(v - speeds[i]).mean()),
            ctrl_cost=float(cost.sum()),
        )
        require(all(abs(row[k] - v0) < 2e-8 for k, v0 in metrics.items()), "Stored score differs")
        require(
            row["trajectory_hash"] == arrays_hash({k: v for k, v in trace.items() if k != "rewards"}),
            "Stored trajectory fingerprint differs",
        )
        scores[cell] = metrics["R"]
        values.update({k + "_" + cell: v0 for k, v0 in metrics.items()})
    for col in "LH":
        for key in list(data):
            if key.startswith("L" + col + "_") and not key.endswith("_rewards"):
                require(
                    np.array_equal(data[key], data["H" + key[1:]]),
                    "Same z yields different cross-goal trajectory",
                )
    return dict(values, **contrasts(scores)), meta["rows"]


def model_tables(root, spec, entry, bank, init_lookup):
    method, seed = entry["method"], entry["training_seed"]
    out = root / "formal" / "models" / method / ("seed%d" % seed)
    binding = read(out / "binding.json")
    require(
        binding["bank"] == bank["index_hash"]
        and binding["registration"] == digest(spec)
        and binding["implementation"] == sha256(root / "implementation.json"),
        "Stale model binding",
    )
    identity = digest(binding)
    pairs = bank["pairs"]
    goals = sorted(g for pair in pairs for g in pair)
    speeds = [t["velocity"] for t in read(root / "tasks.json")["payload"]["tasks"]]
    book = seed_book(spec, "formal")
    raw_hash = {(int(g), r["b"], r["k"]): h for r in bank["entries"] for g, h in r["contexts"].items()}
    z, embeddings, missing = {}, {}, []
    details = defaultdict(list)
    completion = read(out / "complete.json") if (out / "complete.json").exists() else None
    for (g, b, k), h in raw_hash.items():
        path = out / "embeddings" / ("%02d-%s-%02d.npz" % (g, b, k))
        if not path.exists():
            missing.append(str(path.relative_to(out)))
            continue
        m, a = unpack(path)
        require(
            (m["context_goal_id"], m["b"], m["k"], m["context_hash"], m["binding"])
            == (g, b, k, h, identity)
            and a["z_ctrl"].shape[:2] == (3, 1)
            and a["z_repr"].shape == a["z_ctrl"][0].shape
            and m["posterior_seeds"] == [book("posterior", method, seed, k, l) for l in range(3)],
            "Invalid embedding",
        )
        if completion:
            require(
                sha256(path) == completion["embedding_files"][path.name],
                "Embedding differs from acceptance",
            )
        z[g, b, k] = a["z_repr"][0]
        embeddings[g, b, k] = a["z_ctrl"], h
        details["embedding_index"].append(
            dict(
                context_goal_id=g,
                b=b,
                k=k,
                context_hash=h,
                archive=path.name,
                z_repr_hash=array_hash(a["z_repr"]),
                dimensions=a["z_repr"].shape[-1],
                latent_kind=binding["native"]["latent_kind"],
            )
        )
        for l, condition in enumerate(a["z_ctrl"]):
            details["condition_index"].append(
                dict(
                    context_goal_id=g,
                    b=b,
                    k=k,
                    l=l,
                    context_hash=h,
                    z_ctrl_hash=array_hash(condition),
                    posterior_seed=m["posterior_seeds"][l],
                    prior_clear_seed=m["prior_seeds"][l + 1],
                    control_rule=binding["native"]["control_rule"],
                )
            )
    if len(z) == 400:
        stack = np.array([[[z[g, b, k] for k in range(20)] for b in STYLES] for g in goals])
        target, retrieval, agg = geometry(stack)
        details["per_task"] = [dict(r, task=g) for r, g in zip(target, goals)]
        details["retrieval"] = [dict(r, task=goals[r["task_index"]]) for r in retrieval]
        details["geometry_seed"].append(agg)
        for p, (low, high) in enumerate(pairs, 1):
            for b in STYLES:
                dist = [np.linalg.norm(z[low, b, k].astype("float64") - z[high, b, k]) for k in range(20)]
                details["mechanism"].append(dict(pair=p, b=b, Dmech=float(np.mean(dist))))
    per_style = defaultdict(list)
    diagonals = {}
    for p, pair in enumerate(pairs, 1):
        for b in STYLES:
            per_block = []
            complete_quartets = 0
            for k in range(20):
                resets = []
                for l in range(3):
                    path = out / "episodes" / ("P%d-%s-%02d-%d.npz" % (p, b, k, l))
                    if not path.is_file() or any((g, b, k) not in embeddings for g in pair):
                        missing.append(str(path.relative_to(out)))
                        continue
                    base = dict(
                        protocol=spec["protocol"],
                        environment=ENV,
                        method=method,
                        training_seed=seed,
                        checkpoint_hash=binding["inputs"]["checkpoint_hash"],
                        binding=identity,
                        pair=p,
                        b=b,
                        k=k,
                        l=l,
                    )
                    try:
                        if completion:
                            require(
                                sha256(path) == completion["episode_files"][path.name],
                                "Quartet differs from acceptance",
                            )
                        values, rows = audit_quartet(
                            path,
                            base,
                            pair,
                            speeds,
                            binding["backend"]["dt"],
                            embeddings,
                            init_lookup,
                            book("eval_reset", k, l),
                            book("eval_action", k, l),
                            binding["backend"],
                        )
                    except Exception as exc:
                        missing.append(dict(file=str(path.relative_to(out)), reason=str(exc)))
                        continue
                    details["episodes"].extend(rows)
                    details["quartets"].append(dict(values, pair=p, b=b, k=k, l=l))
                    resets.append(values)
                complete_quartets += len(resets)
                if len(resets) == 3:
                    avg = means(resets)
                    details["context_returns"].append(dict(avg, pair=p, b=b, k=k))
                    per_block.append(avg)
            if per_block:
                avg = means(per_block)
                details["per_pair"].append(
                    dict(
                        avg,
                        pair=p,
                        b=b,
                        blocks=len(per_block),
                        complete_quartets=complete_quartets,
                        expected_quartets=60,
                    )
                )
                if len(per_block) == 20:
                    per_style[b].append(avg)
                    diagonals[p, b] = avg
        if all((p, b) in diagonals for b in STYLES):
            for g, cell in zip(pair, ("LL", "HH")):
                details["diagonal_behavior"].append(
                    dict(
                        pair=p,
                        task=g,
                        slow_minus_fast=diagonals[p, "slow"]["R_" + cell]
                        - diagonals[p, "fast"]["R_" + cell],
                    )
                )
    full = completion is not None and not missing
    if full:
        require(
            completion["counts"] == [400, 1200, 2400]
            and len(details["episodes"]) == 2400
            and len(completion["episode_files"]) == 600
            and len(completion["embedding_files"]) == 400,
            "Incorrect accounting",
        )
        styles = [means(per_style[b]) for b in STYLES]
        for b, vals in zip(STYLES + ("both",), styles + [means(styles)]):
            details["control_seed"].append(dict(vals, b=b))
    return details, dict(
        status="complete" if full else "incomplete",
        missing=missing,
        episodes=len(details["episodes"]),
        embeddings=len(z),
    )


def publish(root, spec):
    bank = check_bank(root, "formal")
    calibration_bank = check_bank(root, "calibration")
    require(
        read(root / "formal/bank/binding.json")["calibration"] == calibration_bank["index_hash"],
        "Formal bank uses a different calibration",
    )
    calibration = read(root / "calibration/bank/calibration.json")
    paper = root / "paper"
    donor = read(root / "donors.json")["donors"]
    interventions = []
    for pair in calibration["by_pair"]:
        for style in STYLES:
            runs = [r for r in calibration["trajectories"] if r["b"] == style]
            q = np.percentile([r["mean_v"] for r in runs], [0, 25, 50, 75, 100])
            vals = pair[style]
            interventions.append(
                dict(
                    pair=pair["pair"],
                    b=style,
                    low=pair["low"],
                    high=pair["high"],
                    donor_task=donor[style]["task"],
                    source_mode=donor[style]["mode"],
                    blocks=len(runs),
                    min_v=q[0],
                    q25_v=q[1],
                    median_v=q[2],
                    q75_v=q[3],
                    max_v=q[4],
                    ties=vals["ties"],
                    fraction_low=vals["fraction_low"],
                    fraction_high=vals["fraction_high"],
                    reward_difference_rms=float(np.sqrt(np.mean(np.square(vals["reward_difference_rms"])))),
                    directional_conflict=pair["directional_conflict"],
                )
            )
    table(paper / "calibration.csv", interventions)
    validation = []
    for entry in bank["entries"]:
        m, a = unpack(root / "formal/bank" / entry["file"])
        for p, (lo, hi) in enumerate(bank["pairs"], 1):
            err = m["cross_goal_errors"]
            gap = a["reward_" + str(lo)] - a["reward_" + str(hi)]
            validation.append(
                dict(
                    pair=p,
                    b=entry["b"],
                    k=entry["k"],
                    length=len(gap),
                    max_s_error=max(err[str(lo)]["observations"], err[str(hi)]["observations"]),
                    max_action_error=max(err[str(lo)]["actions"], err[str(hi)]["actions"]),
                    max_next_s_error=max(
                        err[str(lo)]["next_observations"], err[str(hi)]["next_observations"]
                    ),
                    rms=float(np.sqrt(np.mean(gap**2))),
                    strict_pair=m["metrics"]["strict_pair"][str(p)],
                    min_reward_gap=float(gap.min()),
                    max_reward_gap=float(gap.max()),
                )
            )
    table(paper / "bank_validation.csv", validation)
    combined, coverage, initials = defaultdict(list), [], {}
    audited = {}
    if (root / "audit.json").is_file():
        audited = {(r["method"], r["training_seed"]): r for r in read(root / "audit.json")["models"]}
    for entry in spec["models"]:
        method, seed = entry["method"], entry["training_seed"]
        label = dict(method=method, training_seed=seed)
        try:
            details, status = model_tables(root, spec, entry, bank, initials)
            for name, rows in details.items():
                combined[name].extend(dict(r, **label) for r in rows)
        except Exception as e:
            resource = audited.get((method, seed), {})
            status = dict(status="unavailable_or_invalid", reason=resource.get("reason", str(e)))
        coverage.append(dict(status, **label))
    for name in (
        "embedding_index",
        "condition_index",
        "per_task",
        "mechanism",
        "retrieval",
        "geometry_seed",
        "episodes",
        "quartets",
        "context_returns",
        "per_pair",
        "diagonal_behavior",
        "control_seed",
    ):
        rows = list(combined[name])
        if name in ("geometry_seed", "control_seed"):
            existing = {(r["method"], r["training_seed"]) for r in rows}
            rows = [dict(r, status="complete") for r in rows]
            for c in coverage:
                if (c["method"], c["training_seed"]) not in existing:
                    for b in STYLES + ("both",) if name == "control_seed" else (None,):
                        r = dict(
                            method=c["method"],
                            training_seed=c["training_seed"],
                            status=c["status"],
                            reason=c.get("reason", "required keys incomplete; see coverage.json"),
                        )
                        rows.append(dict(r, b=b) if b else r)
        table(paper / (name + ".csv"), rows)
    for name in ("geometry_seed", "control_seed"):
        summaries = []
        groups = defaultdict(list)
        for r in combined[name]:
            groups[r["method"], r.get("b", "both")].append(r)
        for (method, b), rows in groups.items():
            for metric in rows[0]:
                if metric in ("method", "training_seed", "b"):
                    continue
                values = [r[metric] for r in rows if r[metric] is not None]
                summaries.append(
                    dict(
                        method=method,
                        b=b,
                        metric=metric,
                        seeds=len(values),
                        mean=float(np.mean(values)) if values else None,
                        sample_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    )
                )
        table(paper / (name + "_summary.csv"), summaries)
    write(paper / "coverage.json", coverage, replace=True)
    table(paper / "coverage.csv", [{k: v for k, v in row.items() if k != "missing"} for row in coverage])
    plot(paper, combined, calibration)
    return coverage


def plot(paper, combined, calibration):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for j, b in enumerate(STYLES):
        vals = [r["mean_v"] for r in calibration["trajectories"] if r["b"] == b]
        ax.scatter(np.full(len(vals), j) + np.linspace(-0.08, 0.08, len(vals)), vals, color="C" + str(j))
        ax.plot([j - 0.18, j + 0.18], [np.median(vals)] * 2, color="black")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(STYLES)
    ax.set_ylabel("Trajectory mean forward speed (m/s)")
    fig.tight_layout()
    atomic(paper / "calibration.png", lambda f: fig.savefig(f, format="png", dpi=160), replace=True)
    plt.close(fig)
    for name, metrics in [
        ("geometry_seed", ["D0", "Dbeh", "excess", "cross_retrieval"]),
        ("control_seed", ["delta_L", "delta_H", "Gmatch"]),
    ]:
        rows = combined[name]
        fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4.5), squeeze=False)
        for ax, metric in zip(axes[0], metrics):
            labels = sorted({r["method"] + (" / " + r["b"] if "b" in r else "") for r in rows})
            for r in rows:
                label = r["method"] + (" / " + r["b"] if "b" in r else "")
                ax.scatter(
                    labels.index(label) + (r["training_seed"] - 1.5) * 0.055,
                    r[metric],
                    color="C" + str(r["training_seed"]),
                    label="seed " + str(r["training_seed"]),
                )
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=70, ha="right")
            ax.set_title(metric)
            if metric == "cross_retrieval":
                ax.axhline(0.1, ls="--", color="gray")
            else:
                ax.axhline(0, lw=0.5, color="gray")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        legend = dict(zip(labels, handles))
        if legend:
            fig.legend(legend.values(), legend.keys(), loc="upper center", ncol=4)
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        atomic(paper / (name + ".png"), lambda f: fig.savefig(f, format="png", dpi=160), replace=True)
        plt.close(fig)
