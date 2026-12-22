"""Same-goal paired geometry, one-shot returns and publication tables."""
from collections import defaultdict

import numpy as np

from encoder_crossover.analysis import geometry, means, table
from encoder_crossover.storage import STYLES, require, sha256, write

from .reuse import FormalRun, PAIRS, PROTOCOL

GEOMETRY = (
    "D_L_over_B",
    "D_H_over_B",
    "D_all_over_B",
    "cross_retrieval",
    "D_L",
    "D_H",
    "D_all",
    "B",
    "B_S",
    "B_F",
    "within_slow",
    "within_fast",
)
CONTROL = ("J_LS", "J_LF", "A_L", "J_HF", "J_HS", "A_H", "A", "worst_direction", "abs_A_L", "abs_A_H")


def matched_returns(cells):
    low = cells["J_LS"] - cells["J_LF"]
    high = cells["J_HF"] - cells["J_HS"]
    return dict(cells, A_L=low, A_H=high, A=(low + high) / 2)


def paired_geometry(stack):
    stack = np.asarray(stack, dtype="float64")
    task, retrieval, ref = geometry(stack)
    distances = np.linalg.norm(stack[:, 0] - stack[:, 1], axis=-1)
    blocks = distances.mean(axis=1)
    low, high = blocks[::2].mean(), blocks[1::2].mean()
    b = (ref["Ssep_slow"] + ref["Ssep_fast"]) / 2
    # Scale the roundoff threshold by the magnitude of the input coordinates.
    tol = 32 * np.finfo(np.float64).eps * np.max(np.linalg.norm(stack, axis=-1))
    row = dict(
        D_L=float(low),
        D_H=float(high),
        D_all=float((low + high) / 2),
        B=float(b),
        B_S=ref["Ssep_slow"],
        B_F=ref["Ssep_fast"],
        B_tolerance=float(tol),
        B_degenerate=bool(b <= tol),
        within_slow=ref["within_slow"],
        within_fast=ref["within_fast"],
        cross_retrieval=ref["cross_retrieval"],
        slow_to_fast=ref["slow_to_fast"],
        fast_to_slow=ref["fast_to_slow"],
        retrieval_chance=0.1,
    )
    for metric in ("D_L", "D_H", "D_all"):
        row[metric + "_over_B"] = row[metric] / b if b > tol else None
    return distances, task, retrieval, row


def model_rows(model):
    rows = defaultdict(list)
    gaps = []
    goals = [g for pair in PAIRS for g in pair]
    latents = {}
    for p, pair in enumerate(PAIRS, 1):
        for g, side in zip(pair, "LH"):
            for k in range(20):
                for b in STYLES:
                    tape = model.run.tapes[k, b]
                    try:
                        latent = model.embedding(g, b, k)
                    except (OSError, ValueError, KeyError) as exc:
                        gaps.append(dict(kind="embedding", pair=p, task=g, b=b, k=k, reason=str(exc)))
                        continue
                    latents[g, b, k] = latent
                    rows["embedding_index"].append(
                        dict(
                            latent[2],
                            task=g,
                            side=side,
                            pair=p,
                            k=k,
                            b=b,
                            target_speed=model.run.speeds[g],
                            context_init=tape["init_hash"],
                        )
                    )
    stack = None
    if len(latents) == 400:
        stack = np.array([[[latents[g, b, k][0] for k in range(20)] for b in STYLES] for g in goals])
        distances, task, retrieval, aggregate = paired_geometry(stack)
        rows["geometry_seed"].append(aggregate)
        for j, g in enumerate(goals):
            rows["geometry_task"].append(
                dict(
                    task=g,
                    pair=j // 2 + 1,
                    side="LH"[j % 2],
                    target_speed=model.run.speeds[g],
                    D=float(distances[j].mean()),
                    within_slow=task[j]["within_slow"],
                    within_fast=task[j]["within_fast"],
                )
            )
            for k in range(20):
                rows["drift_blocks"].append(
                    dict(
                        task=g,
                        pair=j // 2 + 1,
                        side="LH"[j % 2],
                        k=k,
                        target_speed=model.run.speeds[g],
                        d=float(distances[j, k]),
                        context_init=model.run.tapes[k, "slow"]["init_hash"],
                    )
                )
        rows["retrieval"].extend(dict(r, task=goals[r["task_index"]]) for r in retrieval)

    per_pair = []
    for p, pair in enumerate(PAIRS, 1):
        cells = defaultdict(int)
        full = []
        by_task = defaultdict(list)
        for k in range(20):
            resets = []
            for l in range(3):
                scores = {}
                for b, style in zip(STYLES, "SF"):
                    try:
                        archive = model.archive(p, b, k, l)
                        archive_error = None
                    except (OSError, ValueError, KeyError) as exc:
                        archive = None
                        archive_error = str(exc)
                    for g, side in zip(pair, "LH"):
                        try:
                            latent = latents[g, b, k]
                            row = model.episode(p, g, b, k, l, latent, archive)
                        except (OSError, ValueError, KeyError) as exc:
                            gaps.append(
                                dict(
                                    kind="episode",
                                    pair=p,
                                    task=g,
                                    b=b,
                                    k=k,
                                    l=l,
                                    reason=str(exc),
                                    original_archive_error=archive_error,
                                )
                            )
                            continue
                        label = side + style
                        rows["diagonal_episodes"].append(
                            dict(row, side=side, behavior=style, new_cell=label)
                        )
                        scores[label] = row
                        cells[label] += 1
                for g, side in zip(pair, "LH"):
                    slow, fast = scores.get(side + "S"), scores.get(side + "F")
                    if slow is None or fast is None:
                        continue
                    require(
                        slow["init_hash"] == fast["init_hash"]
                        and slow["reset_seed"] == fast["reset_seed"]
                        and slow["action_seed"] == fast["action_seed"],
                        "Slow and fast scoring states/RNG differ",
                    )
                    if slow["z_ctrl_hash"] == fast["z_ctrl_hash"]:
                        require(
                            abs(slow["R"] - fast["R"]) <= 2e-8,
                            "Identical native conditions have different same-goal returns",
                        )
                    match, mismatch = (slow, fast) if side == "L" else (fast, slow)
                    vals = dict(
                        J_S=slow["R"],
                        J_F=fast["R"],
                        J_match=match["R"],
                        J_mismatch=mismatch["R"],
                        attenuation=match["R"] - mismatch["R"],
                    )
                    rows["paired_returns"].append(
                        dict(
                            vals,
                            pair=p,
                            task=g,
                            side=side,
                            k=k,
                            l=l,
                            init_hash=slow["init_hash"],
                            target_speed=model.run.speeds[g],
                            slow_z_ctrl_hash=slow["z_ctrl_hash"],
                            fast_z_ctrl_hash=fast["z_ctrl_hash"],
                        )
                    )
                    by_task[g].append(vals)
                if len(scores) == 4:
                    vals = matched_returns({"J_" + cell: r["R"] for cell, r in scores.items()})
                    rows["four_cells"].append(dict(vals, pair=p, k=k, l=l, low=pair[0], high=pair[1]))
                    resets.append(vals)
            if len(resets) == 3:
                full.append(means(resets))
        for g, side in zip(pair, "LH"):
            values = by_task[g]
            rows["control_task"].append(
                dict(
                    means(values) if len(values) == 60 else {},
                    task=g,
                    side=side,
                    pair=p,
                    pairs=len(values),
                    target_speed=model.run.speeds[g],
                    status="complete" if len(values) == 60 else "incomplete",
                )
            )
        row = dict(
            pair=p,
            low=pair[0],
            high=pair[1],
            low_speed=model.run.speeds[pair[0]],
            high_speed=model.run.speeds[pair[1]],
            blocks=len(full),
            **{"n_" + cell: cells[cell] for cell in ("LS", "LF", "HS", "HF")},
            slow_fast_pairs=sum(len(v) for v in by_task.values()),
        )
        row["status"] = "complete" if len(full) == 20 else "incomplete"
        if len(full) == 20:
            vals = means(full)
            row.update(vals)
            per_pair.append(vals)
        rows["control_pair"].append(row)
    if len(per_pair) == 5:
        require(
            len(model.eval_initials) == 60 and len(set(model.eval_initials.values())) == 60,
            "Scoring resets are not independent",
        )
        vals = means(per_pair)
        rows["control_seed"].append(
            dict(
                vals,
                worst_direction=max(vals["A_L"], vals["A_H"]),
                abs_A_L=abs(vals["A_L"]),
                abs_A_H=abs(vals["A_H"]),
            )
        )
    status = "complete" if not gaps and stack is not None and len(per_pair) == 5 else "incomplete"
    return (
        rows,
        dict(
            status=status,
            embeddings=len(latents),
            episodes=len(rows["diagonal_episodes"]),
            slow_fast_pairs=len(rows["paired_returns"]),
            missing_keys=len(gaps),
        ),
        gaps,
        stack,
    )


def summaries(rows, methods, metrics):
    output = []
    for method in methods:
        r = {x["training_seed"]: x for x in rows if x["method"] == method}
        for key in metrics:
            val = [r[s].get(key) if s in r else None for s in range(4)]
            finite = [x for x in val if x is not None]
            n = len(finite)
            output.append(
                dict(
                    method=method,
                    metric=key,
                    seeds=n,
                    **{"seed%d" % i: v for i, v in enumerate(val)},
                    mean=float(np.mean(finite)) if n else None,
                    sample_sd=float(np.std(finite, ddof=1)) if n > 1 else None,
                )
            )
    return output


def wide_table(rows, methods, metrics):
    lookup = {(r["method"], r["metric"]): r for r in rows}
    return [
        dict(
            method=m,
            **{key: lookup[m, key]["mean"] for key in metrics},
            **{key + "_sd": lookup[m, key]["sample_sd"] for key in metrics},
            **{key + "_n": lookup[m, key]["seeds"] for key in metrics},
        )
        for m in methods
    ]


def method_differences(rows):
    lookup = {(r["method"], r["metric"]): r for r in rows}
    output = []
    for (ours, key), a in lookup.items():
        if not ours.startswith("Ours-") or key not in ("D_all_over_B", "A", "A_L", "A_H"):
            continue
        for (baseline, metric), b in lookup.items():
            if metric != key or baseline.startswith("Ours-") or min(a["seeds"], b["seeds"]) < 2:
                continue
            output.append(
                dict(
                    method=ours,
                    baseline=baseline,
                    metric=key,
                    difference=a["mean"] - b["mean"],
                    unpaired_se=float(
                        np.sqrt(a["sample_sd"] ** 2 / a["seeds"] + b["sample_sd"] ** 2 / b["seeds"])
                    ),
                    ours_n=a["seeds"],
                    baseline_n=b["seeds"],
                )
            )
    return output


def publish(root, out, project=True):
    from .figures import control_figure, projection

    run = FormalRun(root)
    require(out != root and root not in out.parents, "Use a separate output directory")
    manifest = dict(
        protocol=PROTOCOL,
        source_run=str(root),
        source_protocol=run.spec["protocol"],
        registration_hash=sha256(root / "registration.json"),
        implementation_hash=sha256(root / "implementation.json"),
        formal_bank_hash=run.bank["index_hash"],
        donors=run.donors,
        algorithm_hashes={p.name: sha256(p) for p in sorted(out_module_files())},
        one_shot=dict(
            context_steps=200,
            policy_condition="native_frozen",
            actor="deterministic",
            scoring_reset_count=3,
            eval_goal_equals_context_goal=True,
            posterior_rng="shared_by_block_and_reset",
        ),
        task_pairs=PAIRS,
    )
    write(out / "provenance.json", manifest)
    write(
        out / "bank_audit.json",
        dict(
            tapes=list(run.tapes.values()),
            calibration=run.calibration,
            formal_behavior_checks=run.behavior_checks,
            formal_tape_metrics=run.tape_metrics,
            tape_differences=run.tape_differences,
        ),
        replace=True,
    )
    table(
        out / "manipulation.csv",
        [
            dict(
                pair=r["pair"],
                behavior=b,
                directional_conflict=r["directional_conflict"],
                achieved_speed_median=r[b]["median_v"],
                fraction_closer_L=r[b]["fraction_low"],
                fraction_closer_H=r[b]["fraction_high"],
                ties=r[b]["ties"],
            )
            for r in run.behavior_checks
            for b in STYLES
        ],
    )
    table(
        out / "behavior_speed.csv",
        [
            dict(
                behavior=b,
                phase=phase,
                **dict(
                    zip(
                        ("min", "q25", "median", "q75", "max"),
                        np.percentile([r["mean_v"] for r in sample if r["b"] == b], [0, 25, 50, 75, 100]),
                    )
                ),
            )
            for phase, sample in (
                ("calibration", run.calibration["trajectories"]),
                ("formal", run.tape_metrics),
            )
            for b in STYLES
        ],
    )
    all_rows, coverage, missing, models = defaultdict(list), [], [], []
    expected_reset_hashes = {}
    projections = []
    for entry in run.spec["models"]:
        label = dict(method=entry["method"], training_seed=entry["training_seed"])
        try:
            model = run.model(entry, out)
            rows, status, gaps, stack = model_rows(model)
            require(
                all(expected_reset_hashes.get(k, v) == v for k, v in model.eval_initials.items()),
                "Scoring initial states differ across models",
            )
            expected_reset_hashes.update(model.eval_initials)
            for name, items in rows.items():
                all_rows[name].extend(dict(r, **label) for r in items)
            missing.extend(dict(r, **label) for r in gaps)
            models.append(
                dict(
                    label,
                    binding=model.binding,
                    binding_path=str(model.origin / "binding.json"),
                    binding_sha256=sha256(model.origin / "binding.json"),
                    entry=entry,
                )
            )
            if stack is not None and project:
                projections.append((label, stack))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            status = dict(status="invalid_or_missing", reason=str(exc))
        coverage.append(dict(status, **label))
    methods = run.spec["methods"]
    for name in (
        "embedding_index",
        "drift_blocks",
        "geometry_task",
        "retrieval",
        "geometry_seed",
        "diagonal_episodes",
        "paired_returns",
        "four_cells",
        "control_task",
        "control_pair",
        "control_seed",
    ):
        table(out / (name + ".csv"), all_rows[name])
    geom = summaries(all_rows["geometry_seed"], methods, GEOMETRY)
    ctrl = summaries(all_rows["control_seed"], methods, CONTROL)
    for title, data, metrics in [("A", geom, GEOMETRY), ("B", ctrl, CONTROL)]:
        table(out / ("table_" + title + "_by_metric.csv"), data)
        table(out / ("table_" + title + ".csv"), wide_table(data, methods, metrics))
    table(out / "method_differences.csv", method_differences(geom + ctrl))
    write(out / "models_audit.json", models, replace=True)
    write(out / "coverage.json", coverage, replace=True)
    table(out / "coverage.csv", coverage)
    write(out / "missing.json", missing, replace=True)
    control_figure(out, all_rows["control_seed"], methods)
    from .paper import draft

    for label, stack in projections:
        projection(out, label, stack, run.speeds, all_rows["embedding_index"])
    draft(out, geom, ctrl, coverage, run)
    return all(r["status"] == "complete" for r in coverage)


def out_module_files():
    from pathlib import Path

    return Path(__file__).parent.glob("*.py")
