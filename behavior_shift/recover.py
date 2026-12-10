"""Reconstruct missing latents and same-goal episodes in the report directory."""
from encoder_crossover.physics import backend_info, episode_scores
from encoder_crossover.resources import model_inputs
from encoder_crossover.storage import STYLES, array_hash, arrays_hash, pack, require, write

from .reuse import FormalRun, PAIRS


def recover(root, out, method, seed):
    import torch

    from encoder_crossover.__main__ import make_env
    from encoder_crossover.adapters import NativeAdapter
    from encoder_crossover.evaluate import encode, rollout
    from encoder_crossover.native_common import isolated_rng, load_stats, weights_hash

    run = FormalRun(root)
    (entry,) = [r for r in run.spec["models"] if (r["method"], r["training_seed"]) == (method, seed)]
    model = run.model(entry, out)
    binding = model.binding
    stats_path, inputs = model_inputs(run.spec, entry)
    require(inputs == binding["inputs"], "Current model files differ from original binding")
    inference = binding["inference"]
    device = inference["device"]
    torch.set_num_threads(1)
    if device == "cuda":
        require(
            torch.cuda.is_available()
            and torch.cuda.get_device_name() == inference["gpu"]
            and str(torch.__version__) == inference["torch"]
            and torch.version.cuda == inference["cuda"],
            "Use the CUDA device type and software used by the original model",
        )
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    stats = load_stats(stats_path) if stats_path else None
    stats_before = arrays_hash(stats) if stats else None
    env, backend = make_env(run.spec)
    try:
        info = backend_info(env, backend)
        require(info == binding["backend"], "Recovery backend differs from the original model")
        with isolated_rng(0):
            adapter = NativeAdapter(
                entry,
                run.spec["plan"]["shared"]["cheetah-vel"],
                info["obs_dim"],
                info["action_dim"],
                device,
                stats,
            )
        require(
            adapter.report == binding["native"] and weights_hash(adapter.modules) == binding["weights"],
            "Recovery adapter differs from the original model",
        )
        for p, pair in enumerate(PAIRS, 1):
            for k in range(20):
                for b in STYLES:
                    latents = {}
                    for g in pair:
                        try:
                            latents[g] = model.embedding(g, b, k)
                        except FileNotFoundError:
                            raw, h = run.contexts[g, b, k]
                            encode(adapter, model.overlay, raw, g, b, k, 3, entry, run.book, model.id, h)
                            latents[g] = model.embedding(g, b, k)
                    for l in range(3):
                        try:
                            archive = model.archive(p, b, k, l)
                        except FileNotFoundError:
                            archive = None
                        for g in pair:
                            try:
                                model.episode(p, g, b, k, l, latents[g], archive)
                            except FileNotFoundError:
                                reset = run.book("eval_reset", k, l)
                                action = run.book("eval_action", k, l)
                                _, condition, source = latents[g]
                                init, trace = rollout(
                                    adapter, env, condition[l], g, run.speeds[g], reset, action
                                )
                                expected = model.accepted.get("eval_initials", {}).get(
                                    "%d-%d" % (k, l), init
                                )
                                require(
                                    init == expected
                                    and init == model.eval_initials.get((k, l), init)
                                    and init not in run.context_initials,
                                    "Recovery reset does not match",
                                )
                                row = dict(
                                    model.base(p, b, k, l),
                                    context_goal_id=g,
                                    eval_goal_id=g,
                                    reset_seed=reset,
                                    context_hash=source["context_hash"],
                                    z_ctrl_hash=array_hash(condition[l]),
                                    init_hash=init,
                                    status="complete",
                                    **episode_scores(trace, run.speeds[g]),
                                )
                                path = model.single(g, b, k, l)
                                pack(
                                    path,
                                    dict(row=row, init_hash=init, reset_seed=reset, action_seed=action),
                                    trace,
                                )
                                model.episode(p, g, b, k, l, latents[g])
        require(
            weights_hash(adapter.modules) == binding["weights"]
            and (arrays_hash(stats) if stats else None) == stats_before,
            "Frozen parameters changed",
        )
        write(
            model.overlay / "recovery.json",
            dict(
                binding=model.id,
                source_run=str(root),
                method=method,
                training_seed=seed,
                backend=info,
                inference=inference,
            ),
            replace=True,
        )
    finally:
        env.close()
