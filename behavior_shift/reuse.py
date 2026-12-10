"""Verify and reuse formal Cheetah context, latent and rollout archives."""
import numpy as np

from encoder_crossover.bank import calibration_table, check_bank, raw_context, seed_book
from encoder_crossover.physics import REPLAY_FIELDS, episode_scores
from encoder_crossover.resources import load_spec
from encoder_crossover.storage import (
    ENV,
    STYLES,
    array_hash,
    arrays_hash,
    digest,
    read,
    require,
    sha256,
    unpack,
    verified,
)

PROTOCOL = "same-goal-behavior-oneshot-v1"
PAIRS = ((12, 19), (17, 11), (10, 15), (18, 16), (14, 13))


class FormalRun:
    def __init__(self, root):
        self.root = root
        self.spec = load_spec(root)
        self.bank = check_bank(root, "formal")
        cal = check_bank(root, "calibration")
        folder = root / "formal/bank"
        self.settings = read(folder / "binding.json")
        self.donors = read(root / "donors.json")
        self.book = seed_book(self.spec, "formal")
        self.speeds = [t["velocity"] for t in read(root / "tasks.json")["payload"]["tasks"]]
        require(
            tuple(map(tuple, self.bank["pairs"])) == PAIRS and self.bank["contexts"] == 400,
            "Unexpected task pairs or context budget",
        )
        require(
            self.settings["protocol"] == self.spec["protocol"]
            and self.settings["registration"] == digest(self.spec)
            and self.settings["donors"] == digest(self.donors)
            and self.settings["calibration"] == cal["index_hash"],
            "Bank provenance mismatch",
        )
        self.tapes, self.contexts, self.tape_metrics = {}, {}, []
        sources = {}
        goals = [g for pair in PAIRS for g in pair]
        for t in self.bank["entries"]:
            k, b = t["k"], t["b"]
            meta, arrays = unpack(folder / t["file"])
            init = arrays_hash({f[5:]: a for f, a in arrays.items() if f.startswith("init_")})
            require(
                init == t["init_hash"] == meta["init_hash"]
                and meta["identity"]
                == dict(
                    k=k,
                    b=b,
                    reset_seed=self.book("context_reset", k),
                    action_seed=self.book("donor_action", b, k),
                    binding=digest(self.settings),
                ),
                "Tape reset identity mismatch",
            )
            donor = self.donors["donors"][b]
            if donor["mode"] == "sac":
                expected = {key: donor[key] for key in ("path", "sha256")}
            else:
                require(donor["mode"] == "offline_action_replay", "Unknown collection mode")
                expected = donor["formal"][k]
            require(
                meta["source"] == expected
                and set(meta["cross_goal_errors"]) == set(map(str, goals))
                and all(v == 0 for v in meta["same_task_errors"].values())
                and all(v == 0 for errors in meta["cross_goal_errors"].values() for v in errors.values()),
                "Tape source/replay receipt mismatch",
            )
            if expected["path"] not in sources:
                try:
                    verified(expected)
                    sources[expected["path"]] = "hash_verified"
                except OSError:
                    sources[expected["path"]] = "archive_receipt_only"
                except ValueError:
                    sources[expected["path"]] = "source_hash_mismatch"
            for g in goals:
                raw = raw_context(arrays, g)
                h = arrays_hash(raw)
                require(
                    h == t["contexts"][str(g)]
                    and len(raw["rewards"]) == 200
                    and np.allclose(
                        raw["rewards"][:, 0],
                        -abs(arrays["velocity"] - self.speeds[g]) - arrays["cost"],
                        rtol=0,
                        atol=self.settings["reward_atol"],
                    ),
                    "Raw context or reward mismatch",
                )
                self.contexts[g, b, k] = raw, h
            self.tapes[k, b] = dict(
                path=str(folder / t["file"]),
                sha256=t["sha256"],
                init_hash=init,
                context_reset=meta["identity"]["reset_seed"],
                donor_action=meta["identity"]["action_seed"],
                action_hash=array_hash(arrays["actions"]),
                donor_task=donor["task"],
                source_mode=donor["mode"],
                source_receipt=expected,
                source_status=sources[expected["path"]],
            )
            self.tape_metrics.append(meta["metrics"])
        self.behavior_checks = calibration_table(self.tape_metrics, PAIRS)
        self.calibration = read(root / "calibration/bank/calibration.json")
        self.context_initials = {t["init_hash"] for t in self.tapes.values()}
        self.tape_differences = [
            {
                "k": k,
                "action_rms_difference": float(
                    np.sqrt(
                        np.mean(
                            (
                                self.contexts[goals[0], "slow", k][0]["actions"]
                                - self.contexts[goals[0], "fast", k][0]["actions"]
                            )
                            ** 2
                        )
                    )
                ),
            }
            for k in range(20)
        ]

    def model(self, entry, overlay):
        return FormalModel(self, entry, overlay)


class FormalModel:
    def __init__(self, run, entry, overlay):
        self.run, self.entry = run, entry
        self.label = dict(method=entry["method"], training_seed=entry["training_seed"])
        suffix = "%s/seed%d" % (entry["method"], entry["training_seed"])
        self.origin = run.root / "formal/models" / suffix
        self.overlay = overlay / "supplement" / suffix
        self.binding = read(self.origin / "binding.json")
        b = self.binding
        require(
            all(b[k] == v for k, v in self.label.items())
            and b["bank"] == run.bank["index_hash"]
            and b["registration"] == digest(run.spec)
            and b["implementation"] == sha256(run.root / "implementation.json")
            and b["backend"] == run.settings["backend"]
            and b["native"]["strict_loading"] is True
            and b["native"]["action_rule"] == "native_deterministic"
            and b["inputs"]["checkpoint_hash"] == digest([r["sha256"] for r in entry["checkpoint_files"]])
            and b["inputs"]["config_hash"] == entry["config_file"]["sha256"],
            "Model provenance mismatch",
        )
        self.id = digest(b)
        path = self.origin / "complete.json"
        self.accepted = read(path) if path.is_file() else {}
        if self.accepted:
            require(
                self.accepted["counts"] == [400, 1200, 2400]
                and all(self.accepted[k] == v for k, v in b.items()),
                "Invalid formal completion receipt",
            )
        self.eval_initials = {}

    def base(self, p, b, k, l):
        return dict(
            self.label,
            protocol=self.run.spec["protocol"],
            environment=ENV,
            checkpoint_hash=self.binding["inputs"]["checkpoint_hash"],
            binding=self.id,
            pair=p,
            b=b,
            k=k,
            l=l,
        )

    def embedding(self, g, b, k):
        name = "%02d-%s-%02d.npz" % (g, b, k)
        path = self.origin / "embeddings" / name
        if not path.exists():
            path = self.overlay / "embeddings" / name
        book, key = self.run.book, (self.label["method"], self.label["training_seed"], k)
        h = self.run.contexts[g, b, k][1]
        meta, arrays = unpack(path)
        require(
            meta
            == dict(
                binding=self.id,
                context_goal_id=g,
                b=b,
                k=k,
                context_hash=h,
                posterior_seeds=[book("posterior", *key, l) for l in range(3)],
                prior_seeds=[book("prior_clear", *key, l) for l in (-1, 0, 1, 2)],
                repr_seed=book("representation", *key, -1),
            ),
            "Embedding/context/RNG mismatch",
        )
        d = self.binding["native"]["latent_dim"]
        z, ctrl = arrays["z_repr"], arrays["z_ctrl"]
        require(
            z.shape == (1, d)
            and ctrl.shape == (3, 1, d)
            and np.isfinite(z).all()
            and np.isfinite(ctrl).all(),
            "Invalid native latent",
        )
        sha = sha256(path)
        if self.accepted and self.origin in path.parents:
            require(
                sha == self.accepted["embedding_files"][name], "Embedding differs from completion receipt"
            )
        return (
            z[0],
            ctrl,
            dict(
                context_hash=h,
                z_repr_hash=array_hash(z),
                path=str(path),
                sha256=sha,
                repr_seed=meta["repr_seed"],
                posterior_seeds=meta["posterior_seeds"],
            ),
        )

    def archive(self, p, b, k, l):
        path = self.origin / "episodes" / ("P%d-%s-%02d-%d.npz" % (p, b, k, l))
        meta, arrays = unpack(path)
        sha = sha256(path)
        if self.accepted:
            require(
                sha == self.accepted["episode_files"][path.name], "Episode archive differs from receipt"
            )
        require(
            meta["key"] == self.base(p, b, k, l)
            and len(meta["rows"]) == 4
            and {r["cell"] for r in meta["rows"]} == {"LL", "LH", "HL", "HH"},
            "Invalid quartet identity",
        )
        return meta, arrays, path, sha

    def single(self, g, b, k, l):
        return self.overlay / "episodes" / ("%02d-%s-%02d-%d.npz" % (g, b, k, l))

    def episode(self, p, g, b, k, l, embedding, archive=None):
        z, controls, context = embedding
        book = self.run.book
        reset, action_seed = book("eval_reset", k, l), book("eval_action", k, l)
        if archive:
            meta, arrays, path, sha = archive
            cell = "LL" if g == PAIRS[p - 1][0] else "HH"
            row = next(r for r in meta["rows"] if r["cell"] == cell)
            trace = {key[3:]: v for key, v in arrays.items() if key.startswith(cell + "_")}
        else:
            path = self.single(g, b, k, l)
            meta, trace = unpack(path)
            sha = sha256(path)
            row = meta["row"]
        require(
            meta["reset_seed"] == reset
            and meta["action_seed"] == action_seed
            and all(row[key] == v for key, v in self.base(p, b, k, l).items())
            and row["status"] == "complete"
            and row["context_goal_id"] == row["eval_goal_id"] == g
            and row["reset_seed"] == reset
            and row["context_hash"] == context["context_hash"]
            and row["z_ctrl_hash"] == array_hash(controls[l])
            and row["init_hash"] == meta["init_hash"],
            "Episode treatment/reset binding mismatch",
        )
        audit_trace(trace, row, self.run.speeds[g], self.binding["backend"])
        init = row["init_hash"]
        if self.accepted:
            require(
                init == self.accepted["eval_initials"]["%d-%d" % (k, l)],
                "Reset differs from formal receipt",
            )
        require(
            init not in self.run.context_initials and init == self.eval_initials.setdefault((k, l), init),
            "Scoring initial state is unpaired or overlaps context",
        )
        return dict(
            row,
            target_speed=self.run.speeds[g],
            action_seed=action_seed,
            trajectory_file=str(path),
            trajectory_file_sha256=sha,
        )


def audit_trace(trace, row, speed, backend):
    require(
        set(trace) == set(REPLAY_FIELDS) | {"rewards"}
        and all(np.isfinite(a).all() for a in trace.values()),
        "Missing or nonfinite rollout arrays",
    )
    v = (trace["x_after"] - trace["x_before"]) / backend["dt"]
    low, high = np.asarray(backend["low"]), np.asarray(backend["high"])
    phys = np.clip(low + (trace["actions"] + 1) * 0.5 * (high - low), low, high)
    cost = 0.05 * np.square(phys).sum(axis=1)
    require(
        np.array_equal(trace["actions"], np.clip(trace["command"], -1, 1))
        and np.array_equal(trace["physical"], phys)
        and np.array_equal(trace["velocity"], v)
        and np.array_equal(trace["step"], np.arange(200))
        and np.array_equal(trace["episode_end"][:, 0], np.arange(200) == 199)
        and np.allclose(cost, trace["cost"], atol=1e-10, rtol=0)
        and np.allclose(trace["rewards"][:, 0], -abs(v - speed) - cost, atol=1e-10, rtol=0),
        "Rollout physics mismatch",
    )
    actual = episode_scores(trace, speed)
    require(
        all(abs(row[k] - actual[k]) <= 2e-8 for k in ("R", "mean_v", "MAE_track", "ctrl_cost"))
        and all(row[k] == actual[k] for k in ("T", "done_reason", "trajectory_hash")),
        "Episode score mismatch",
    )
