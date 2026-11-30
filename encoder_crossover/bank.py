"""Build shared action tapes, measured calibration and strictly matched reward copies."""
from pathlib import Path
import sys
import numpy as np

from .physics import REPLAY_FIELDS, backend_info, compare, trajectory
from .resources import shared_inputs
from .storage import (
    ENV,
    STYLES,
    Seeds,
    arrays_hash,
    digest,
    pack,
    read,
    require,
    sha256,
    task_pairs,
    unpack,
    verified,
    write,
)

BLOCKS = {"calibration": 10, "smoke": 2, "formal": 20}


def seed_book(spec, mode):
    protocol = spec["protocol"] if mode == "formal" else spec["protocol"] + "/" + mode
    return Seeds(protocol, spec["master_seed"])


def sources(spec, tasks, dataset, probe=False):
    speeds = [t["velocity"] for t in tasks["tasks"]]
    ordered = sorted(tasks["train_tasks"], key=speeds.__getitem__)
    data = Path(spec["data_root"])
    ids = dict(zip(STYLES, [ordered[0], ordered[-1]]))
    step = spec["donor_step"]
    actors = {b: data / ("goal_idx" + str(g)) / ("actor_step%d.pkl" % step) for b, g in ids.items()}
    mode = spec["source_mode"]
    if mode == "auto":
        mode = "sac" if all(p.is_file() for p in actors.values()) else "offline_action_replay"
    result = {}
    seen = set()
    book = seed_book(spec, "selection")
    for b, g in ids.items():
        pool = sorted(
            (r for r in dataset["files"] if r["task_id"] == g and r["checkpoint"] == step),
            key=lambda r: r["path"],
        )
        require(pool, "Step/source task absent from the release dataset: " + str(g))
        record = dict(task=g, mode=mode, step=step)
        if mode == "sac":
            record.update(path=str(actors[b]), sha256=sha256(actors[b]))
        else:
            counts = dict(BLOCKS)
            if probe:
                counts["probe"] = 20
            require(
                len(pool) >= sum(counts.values()),
                "Need %d disjoint source trajectories per donor" % sum(counts.values()),
            )
            order = np.random.RandomState(book("source_selection", b)).permutation(len(pool))
            i = 0
            for phase, count in counts.items():
                chosen = []
                for n in order[i : i + count]:
                    row = pool[n]
                    path = data / row["path"]
                    require(
                        path.parent.name == "goal_idx%d" % g
                        and row["rows"] == 200
                        and row["sha256"] not in seen,
                        "Invalid or overlapping source trajectory",
                    )
                    seen.add(row["sha256"])
                    chosen.append(dict(path=str(path), sha256=row["sha256"], rows=[0, 200]))
                record[phase] = chosen
                i += count
        result[b] = record
    return dict(donors=result, seed_map=book.mapping)


def actions_for(env, record, phase, k, cache):
    if record["mode"] == "offline_action_replay":
        ref = record[phase][k]
        data = np.load(str(verified(ref)), allow_pickle=True)  # Hash-bound original object array.
        require(data.shape == (200, 4), "Expected 200 ordered (s,a,r,s_next) rows")
        require(
            all(np.array_equal(x, y) for x, y in zip(data[:-1, 3], data[1:, 0])),
            "Discontinuous offline tape",
        )
        actions = np.stack(data[:, 1]).astype("float64")
        require(
            actions.shape == (200, env.action_space.shape[0])
            and np.isfinite(actions).all()
            and np.max(np.abs(actions)) <= 1,
            "Invalid normalized offline actions",
        )
        return lambda obs, t: actions[t], ref
    import torch
    from rlkit.torch.sac.pytorch_sac.agent.actor import DiagGaussianActor
    from rlkit.torch.sac.pytorch_sac.agent.sac import SACAgent

    if record["task"] not in cache:
        actor = DiagGaussianActor(
            env.observation_space.shape[0], env.action_space.shape[0], 1024, 2, [-5, 2]
        )
        state = torch.load(str(verified(record)), map_location="cpu")
        actor.load_state_dict(state, strict=True)
        from types import SimpleNamespace

        cache[record["task"]] = SimpleNamespace(
            actor=actor.eval().requires_grad_(False), device="cpu", action_range=(-1.0, 1.0)
        )

    def act(obs, t):
        with torch.no_grad():
            return SACAgent.act(cache[record["task"]], obs, sample=True)

    return act, {key: record[key] for key in ("path", "sha256")}


def calibration_table(records, pairs):
    rows = []
    for p, (low, high) in enumerate(pairs, 1):
        item = dict(pair=p, low=low, high=high)
        median = {}
        for b in STYLES:
            samples = [r for r in records if r["b"] == b]
            decisions = np.array([r["closer"][str(p)] for r in samples])
            med = float(np.median([r["mean_v"] for r in samples]))
            item[b] = dict(
                median_v=med,
                fraction_low=float(np.mean(decisions < 0)),
                fraction_high=float(np.mean(decisions > 0)),
                ties=int(np.sum(decisions == 0)),
                reward_difference_rms=[r["reward_rms"][str(p)] for r in samples],
            )
            median[b] = med
        item["directional_conflict"] = (
            median["slow"] < median["fast"]
            and item["slow"]["fraction_low"] > 0.5
            and item["fast"]["fraction_high"] > 0.5
        )
        rows.append(item)
    return rows


def build(root, spec, mode, env, backend):
    from .native_common import isolated_rng

    tasks, dataset = shared_inputs(spec)
    pairs = task_pairs(tasks)
    active_pairs = goals_for(tasks, mode)
    goals = [g for pair in active_pairs for g in pair]
    speeds = [t["velocity"] for t in tasks["tasks"]]
    book = seed_book(spec, mode)
    out = root / mode / "bank"
    source = sources(spec, tasks, dataset, probe=mode == "probe")
    if source["donors"]["slow"]["mode"] == "sac":
        root_path = Path(spec["plan"]["reference_root"]).resolve()
        refs = {Path(r["path"]).resolve(): r for r in spec["plan"]["source_files"]}
        for name in ("agent/sac.py", "agent/actor.py", "utils.py"):
            verified(refs[root_path / "rlkit/torch/sac/pytorch_sac" / name])
        sys.path.insert(0, str(root_path))
    if mode == "probe":
        core = read(root / "donors.json")
        for b in STYLES:
            require(
                {k: v for k, v in source["donors"][b].items() if k != "probe"} == core["donors"][b],
                "Seen probe donor selection changed relative to core",
            )
        write(out / "donors.json", source)
    else:
        write(root / "donors.json", source)
    settings = dict(
        protocol=book.protocol,
        registration=digest(spec),
        donors=digest(source),
        backend=backend_info(env, backend),
        task_hash=spec["plan"]["shared"][ENV]["task_manifest.json"]["sha256"],
        tolerances={k: 0 for k in REPLAY_FIELDS},
        reward_atol=1e-10,
    )
    if mode != "calibration":
        settings["calibration"] = check_bank(root, "calibration")["index_hash"]
    write(out / "binding.json", settings)
    entries, records, cache = [], [], {}
    blocks = 20 if mode == "probe" else BLOCKS[mode]
    for k in range(blocks):
        seed = book("context_reset", k)
        initial_hash = None
        for b in STYLES:
            donor = source["donors"][b]
            path = out / ("%02d-%s.npz" % (k, b))
            action_seed = book("donor_action", b, k)
            identity = dict(k=k, b=b, reset_seed=seed, action_seed=action_seed, binding=digest(settings))
            if path.exists():
                meta, arrays = unpack(path)
                require(meta["identity"] == identity, "Stale tape binding")
            else:
                act, ref = actions_for(env, donor, mode, k, cache)
                with isolated_rng(action_seed):
                    init, tape = trajectory(env, donor["task"], speeds[donor["task"]], seed, act)
                command = lambda obs, t: tape["command"][t]
                init_id = arrays_hash(init)
                require(initial_hash in (None, init_id), "Slow/fast initial state mismatch")
                same, repeat = trajectory(env, donor["task"], speeds[donor["task"]], seed, command)
                require(arrays_hash(same) == init_id, "Same-task initial state mismatch")
                errors = compare(tape, repeat, REPLAY_FIELDS + ("rewards",))
                arrays = dict(tape)
                arrays.update({"init_" + key: v for key, v in init.items()})
                cross = {}
                for g in goals:
                    other, replay = trajectory(env, g, speeds[g], seed, command)
                    require(arrays_hash(other) == init_id, "Cross-task initial state mismatch")
                    cross[str(g)] = compare(tape, replay)
                    arrays["reward_" + str(g)] = replay["rewards"]
                v = tape["velocity"]
                rms, closer = {}, {}
                for p, (low, high) in enumerate(active_pairs, 1):
                    gap = arrays["reward_" + str(low)] - arrays["reward_" + str(high)]
                    rms[str(p)] = float(np.sqrt(np.mean(gap**2)))
                    closer[str(p)] = int(
                        np.sign(np.mean(abs(v - speeds[low])) - np.mean(abs(v - speeds[high])))
                    )
                metrics = dict(
                    b=b,
                    k=k,
                    mean_v=float(v.mean()),
                    speed_quantiles=np.percentile(v, [0, 25, 50, 75, 100]).tolist(),
                    action_rms=float(np.sqrt(np.mean(tape["actions"] ** 2))),
                    action_saturation=float(np.mean(np.abs(tape["actions"]) >= 0.999)),
                    length=len(v),
                    closer=closer,
                    reward_rms=rms,
                    weak_pairs=[p for p, r in rms.items() if r <= 1e-10],
                    strict_pair={p: r > 1e-10 for p, r in rms.items()},
                )
                meta = dict(
                    identity=identity,
                    source=ref,
                    init_hash=init_id,
                    same_task_errors=errors,
                    cross_goal_errors=cross,
                    metrics=metrics,
                )
                pack(path, meta, arrays)
            require(initial_hash in (None, meta["init_hash"]), "Slow/fast initial state mismatch")
            initial_hash = meta["init_hash"]
            records.append(meta["metrics"])
            entries.append(
                dict(
                    file=path.name,
                    sha256=sha256(path),
                    k=k,
                    b=b,
                    init_hash=initial_hash,
                    contexts={str(g): arrays_hash(raw_context(arrays, g)) for g in goals},
                )
            )
    index = dict(
        mode=mode,
        pairs=active_pairs,
        blocks=blocks,
        entries=entries,
        binding=digest(settings),
        contexts=len(entries) * len(goals),
        seed_map=book.mapping,
    )
    if mode == "calibration":
        write(
            out / "calibration.json", dict(trajectories=records, by_pair=calibration_table(records, pairs))
        )
        index["calibration_report_hash"] = sha256(out / "calibration.json")
    write(out / "manifest.json", dict(index, index_hash=digest(index)))
    return check_bank(root, mode)


def raw_context(arrays, goal):
    return dict(
        observations=arrays["observations"],
        actions=arrays["actions"],
        rewards=arrays["reward_" + str(goal)],
        next_observations=arrays["next_observations"],
        episode_end=arrays["episode_end"],
    )


def goals_for(tasks, mode):
    if mode == "probe":
        seen = sorted(tasks["train_tasks"], key=lambda i: tasks["tasks"][i]["velocity"])
        return list(zip(seen[:5], seen[5:]))
    pairs = task_pairs(tasks)
    return pairs[:1] if mode == "smoke" else pairs


def check_bank(root, mode):
    out = root / mode / "bank"
    index = read(out / "manifest.json")
    checksum = index.pop("index_hash")
    require(
        checksum == digest(index) and index["binding"] == digest(read(out / "binding.json")),
        "Invalid bank manifest",
    )
    expected = goals_for(read(root / "tasks.json")["payload"], mode)
    require(index["pairs"] == [list(p) for p in expected] and index["mode"] == mode, "Incorrect bank goals")
    keys = {(r["k"], r["b"]) for r in index["entries"]}
    blocks = 20 if mode == "probe" else BLOCKS[mode]
    require(
        keys == {(k, b) for k in range(blocks) for b in STYLES}
        and len(keys) == len(index["entries"])
        and index["contexts"] == len(keys) * 2 * len(expected),
        "Incomplete bank",
    )
    initials = {r["k"]: r["init_hash"] for r in index["entries"]}
    require(
        len(set(initials.values())) == blocks
        and all(initials[r["k"]] == r["init_hash"] for r in index["entries"]),
        "Independent context reset blocks collapsed or styles start differently",
    )
    for other in ("calibration", "smoke", "formal"):
        previous = root / other / "bank/manifest.json"
        if other != mode and previous.is_file():
            require(
                set(initials.values()).isdisjoint(r["init_hash"] for r in read(previous)["entries"]),
                "Context initial state reused across phases",
            )
    for entry in index["entries"]:
        require(
            sha256(out / entry["file"]) == entry["sha256"]
            and set(entry["contexts"]) == {str(g) for pair in expected for g in pair},
            "Changed tape or missing reward copies",
        )
    if mode == "calibration":
        require(
            sha256(out / "calibration.json") == index["calibration_report_hash"],
            "Calibration report changed",
        )
    return dict(index, index_hash=checksum)
