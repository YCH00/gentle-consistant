"""One frozen method/seed per process. Four cells share immutable conditions and reset."""
from pathlib import Path
import traceback
import uuid
import numpy as np
import torch

from .adapters import NativeAdapter
from .bank import check_bank, raw_context, seed_book
from .native_common import isolated_rng, load_stats, weights_hash
from .physics import backend_info, compare, episode_scores, trajectory
from .resources import model_inputs
from .storage import (
    ENV,
    STYLES,
    array_hash,
    arrays_hash,
    budget,
    digest,
    pack,
    read,
    require,
    sha256,
    unpack,
    write,
)


def infer(adapter, raw, book, entry, k, l, representation):
    key = (entry["method"], entry["training_seed"], k, l)
    seed = book("representation" if representation else "posterior", *key)
    prior = book("prior_clear", *key)
    with isolated_rng(seed):
        val = adapter.infer(raw, representation=representation, prior_seed=prior)
    z = val.detach().cpu().numpy().copy()
    require(z.shape == (1, adapter.latent_dim) and np.isfinite(z).all(), "Invalid native latent")
    return z


def encode(adapter, out, raw, g, b, k, count, entry, book, binding, raw_hash):
    path = out / "embeddings" / ("%02d-%s-%02d.npz" % (g, b, k))
    identity = dict(binding=binding, context_goal_id=g, b=b, k=k, context_hash=raw_hash)
    # Always enumerate RNG keys on resume so receipts are identical.
    keys = (entry["method"], entry["training_seed"], k)
    identity["posterior_seeds"] = [book("posterior", *keys, l) for l in range(count)]
    identity["prior_seeds"] = [book("prior_clear", *keys, l) for l in [-1] + list(range(count))]
    identity["repr_seed"] = book("representation", *keys, -1)
    if book.protocol.endswith("/smoke"):
        identity["repeat_repr_seed"] = book("representation", *keys, -2)
        identity["repeat_prior_seed"] = book("prior_clear", *keys, -2)
    if path.exists():
        meta, arrays = unpack(path)
        require(meta == identity, "Embedding binding mismatch")
    else:
        z = infer(adapter, raw, book, entry, k, -1, True)
        if book.protocol.endswith("/smoke"):
            repeat = infer(adapter, raw, book, entry, k, -2, True)
            require(np.array_equal(z, repeat), "Representation changes with the RNG")
        arrays = dict(z_repr=z)
        if getattr(adapter.agent, "use_ib", False):
            arrays["posterior_variance"] = adapter.agent.z_vars.detach().cpu().numpy().copy()
        elif adapter.method == "UNICORN-SS":
            arrays["transition_pre_tanh_variance"] = (
                adapter.modules["encoder"].log_var.exp().clamp(0.1, 10.0).detach().cpu().numpy()
            )
        arrays["z_ctrl"] = np.stack([infer(adapter, raw, book, entry, k, l, False) for l in range(count)])
        pack(path, identity, arrays)
    return arrays["z_ctrl"]


class BoundActor:
    def __init__(self, adapter, z):
        self.adapter = adapter
        self.z = adapter.tensor(z.copy())
        self.calls = 0
        policy = adapter.modules["policy"]
        # get_actions in legacy policies calls forward directly; the first Linear is always invoked as a module.
        self.handle = policy.fcs[0].register_forward_pre_hook(self.inspect)

    def inspect(self, module, inputs):
        require(
            torch.equal(inputs[0][..., -self.z.shape[-1] :], self.z), "Actual actor input condition changed"
        )
        self.calls += 1

    def __call__(self, obs, step):
        return self.adapter.act(obs, self.z)


def rollout(adapter, env, z, goal, speed, reset, action_seed):
    actor = BoundActor(adapter, z)
    try:
        with isolated_rng(action_seed), torch.no_grad():
            initial, trace = trajectory(env, goal, speed, reset, actor)
        require(
            actor.calls == len(trace["step"]) and np.array_equal(z, actor.z.cpu().numpy()),
            "Fixed-condition audit failed",
        )
        return arrays_hash(initial), trace
    finally:
        actor.handle.remove()


def quartet(path, adapter, env, pair, codes, contexts, speeds, base, reset, action_seed, self_test):
    if path.exists():
        meta, _ = unpack(path)
        require(
            meta["key"] == base
            and meta["reset_seed"] == reset
            and meta["action_seed"] == action_seed
            and meta["condition_hashes"] == [array_hash(z) for z in codes],
            "Existing quartet differs",
        )
        return meta["init_hash"]
    rows, arrays, refs = [], {}, {}
    init_hash = None
    for row, i in enumerate(pair):
        for col, g in enumerate(pair):
            cell = "LH"[row] + "LH"[col]
            z = codes[col]
            initial, trace = rollout(adapter, env, z, i, speeds[i], reset, action_seed)
            require(init_hash in (None, initial), "Four-cell reset mismatch")
            init_hash = initial
            if row == 0:
                refs[col] = trace
            else:
                compare(refs[col], trace)
            score = episode_scores(trace, speeds[i])
            rows.append(
                dict(
                    base,
                    eval_goal_id=i,
                    context_goal_id=g,
                    context_hash=contexts[col],
                    z_ctrl_hash=array_hash(z),
                    init_hash=initial,
                    reset_seed=reset,
                    cell=cell,
                    status="complete",
                    **score,
                )
            )
            arrays.update({cell + "_" + name: v for name, v in trace.items()})
    control = None
    if self_test:
        # Repeat the L-column under both scoring goals, with both slots bound to the identical z.
        control = {}
        for row, i in enumerate(pair):
            initial, trace = rollout(adapter, env, codes[0].copy(), i, speeds[i], reset, action_seed)
            require(initial == init_hash, "Self-control reset mismatch")
            cell = "LH"[row] + "L"
            compare({key: arrays[cell + "_" + key] for key in trace}, trace, tuple(trace))
            control[cell] = float(trace["rewards"].sum()) - rows[row * 2]["R"]
            require(abs(control[cell]) <= 2e-8, "Nonzero self-control gain")
    pack(
        path,
        dict(
            key=base,
            reset_seed=reset,
            action_seed=action_seed,
            init_hash=init_hash,
            condition_hashes=[array_hash(z) for z in codes],
            rows=rows,
            self_test=control,
        ),
        arrays,
    )
    return init_hash


def run(root, spec, mode, entry, env, backend, device="cpu"):
    torch.set_num_threads(1)
    index = check_bank(root, mode)
    folder = root / mode / "bank"
    env_info = backend_info(env, backend)
    require(env_info == read(folder / "binding.json")["backend"], "Evaluation backend differs from bank")
    method, seed = entry["method"], entry["training_seed"]
    sub = Path(method) / ("seed%d" % seed)
    out = root / mode / "models" / sub
    stats_file, inputs = model_inputs(spec, entry)
    if inputs["training_task_evidence"].startswith("reconstruction"):
        require(
            backend["native_task_reconstruction_matches"],
            "Training sampler differs from manifest; check run-specific evidence",
        )
    stats = load_stats(stats_file) if stats_file else None
    before_stats = arrays_hash(stats) if stats else None
    inference = {"device": device}
    if device == "cuda":
        require(torch.cuda.is_available(), "Requested CUDA inference is unavailable")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        inference.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    with isolated_rng(0):
        adapter = NativeAdapter(
            entry, spec["plan"]["shared"][ENV], env_info["obs_dim"], env_info["action_dim"], device, stats
        )
    frozen = weights_hash(adapter.modules)
    binding = dict(
        method=method,
        training_seed=seed,
        inputs=inputs,
        weights=frozen,
        bank=index["index_hash"],
        implementation=sha256(root / "implementation.json"),
        registration=digest(spec),
        native=adapter.report.copy(),
        inference=inference,
        environment=ENV,
        backend=env_info,
    )
    if mode == "formal":
        smoke_root = root / "smoke" / "models" / sub
        smoke = read(smoke_root / "complete.json")
        require(
            smoke["counts"] == [8, 8, 16]
            and smoke["weights"] == frozen
            and smoke["inference"] == inference
            and smoke["inputs"] == inputs
            and smoke["registration"] == digest(spec)
            and smoke["implementation"] == binding["implementation"],
            "Missing matching smoke acceptance",
        )
        require(
            smoke["bank"] == check_bank(root, "smoke")["index_hash"] and smoke["backend"] == env_info,
            "Smoke bank/backend changed",
        )
        for folder_name, key, count_expected in [
            ("embeddings", "embedding_files", 8),
            ("episodes", "episode_files", 4),
        ]:
            require(len(smoke[key]) == count_expected, "Incomplete smoke archive")
            for name, expected_hash in smoke[key].items():
                require(sha256(smoke_root / folder_name / name) == expected_hash, "Smoke artifact changed")
        self_receipt, _ = unpack(smoke_root / "episodes/P1-slow-00-0.npz")
        require(
            self_receipt["self_test"] == {"LL": 0.0, "HL": 0.0}, "Smoke lacks the two real self-controls"
        )
    write(out / "binding.json", binding)
    identity = digest(binding)
    blocks, count = budget(mode)
    speeds = [t["velocity"] for t in spec["plan"]["shared"][ENV]["task_payload"]["tasks"]]
    book = seed_book(spec, mode)
    initials, checked, failed = {}, {}, []
    for tape in index["entries"]:
        b, k = tape["b"], tape["k"]
        _, arrays = unpack(folder / tape["file"])
        for p, pair in enumerate(index["pairs"], 1):
            controls, contexts, prepared = [], [], []
            for g in pair:
                raw = raw_context(arrays, g)
                h = arrays_hash(raw)
                require(h == tape["contexts"][str(g)], "Context changed")
                contexts.append(h)
                prepared.append(adapter.prepared(raw))
                controls.append(encode(adapter, out, raw, g, b, k, count, entry, book, identity, h))
            require(
                all(torch.equal(prepared[0][f], prepared[1][f]) for f in adapter.fields if f != "rewards"),
                "Task information leaks into a non-reward input",
            )
            for l in range(count):
                reset, action_seed = book("eval_reset", k, l), book("eval_action", k, l)
                base = dict(
                    protocol=book.protocol,
                    environment=ENV,
                    method=method,
                    training_seed=seed,
                    checkpoint_hash=inputs["checkpoint_hash"],
                    binding=identity,
                    pair=p,
                    b=b,
                    k=k,
                    l=l,
                )
                path = out / "episodes" / ("P%d-%s-%02d-%d.npz" % (p, b, k, l))
                try:
                    initial = quartet(
                        path,
                        adapter,
                        env,
                        pair,
                        [zs[l] for zs in controls],
                        contexts,
                        speeds,
                        base,
                        reset,
                        action_seed,
                        mode == "smoke" and k == 0 and b == "slow",
                    )
                except Exception:
                    receipt = dict(key=base, reset_seed=reset, error=traceback.format_exc())
                    write(out / "failures" / (path.stem + "-" + uuid.uuid4().hex + ".json"), receipt)
                    failed.append(path.name)
                    continue
                require(initials.setdefault((k, l), initial) == initial, "Global eval reset mismatch")
                checked[path.name] = sha256(path)
    require(
        weights_hash(adapter.modules) == frozen and (arrays_hash(stats) if stats else None) == before_stats,
        "Frozen model or RMS mutated",
    )
    embeddings = {p.name: sha256(p) for p in (out / "embeddings").glob("*.npz")}
    n = index["contexts"]
    require(not failed, "Failed quartets: " + str(failed) + "; see failures/")
    require(
        len(set(initials.values())) == blocks * count
        and set(initials.values()).isdisjoint(t["init_hash"] for t in index["entries"]),
        "Independent evaluation reset states collapsed or overlap the context bank",
    )
    require(len(embeddings) == n and len(checked) * 4 == n * count * 2, "Incomplete model result")
    write(out / "condition_seeds.json", book.mapping)
    write(
        out / "complete.json",
        dict(
            binding,
            counts=[n, n * count, len(checked) * 4],
            episode_files=checked,
            embedding_files=embeddings,
            eval_initials={"%d-%d" % key: val for key, val in initials.items()},
        ),
    )
