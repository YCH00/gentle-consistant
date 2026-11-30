"""Raw Cheetah transitions with explicit actuator coordinates and reset evidence."""
import numpy as np

from .storage import arrays_hash, require

REPLAY_FIELDS = (
    "observations",
    "actions",
    "next_observations",
    "episode_end",
    "velocity",
    "physical",
    "command",
    "x_before",
    "x_after",
    "step",
    "cost",
)
NATIVE_FIELDS = ("observations", "actions", "rewards", "next_observations", "episode_end")


def start(env, goal, speed, seed):
    env.seed(seed)
    env.reset_task(goal)  # Performs the reset itself, including sim.reset().
    require(env._step == 0 and env._goal_vel == speed, "Incorrect goal or reset counter")
    obs = np.asarray(env._get_obs()).copy()
    data = env.sim.data
    snapshot = {
        k: np.array(getattr(data, k), copy=True)
        for k in ("qpos", "qvel", "time", "ctrl", "qacc_warmstart", "act")
        if getattr(data, k, None) is not None
    }
    snapshot.update(observation=obs, counter=np.array(env._step))
    return obs, snapshot


def trajectory(env, goal, speed, seed, action):
    obs, initial = start(env, goal, speed, seed)
    rows = {k: [] for k in REPLAY_FIELDS + ("rewards",)}
    low, high = env.action_space.low, env.action_space.high
    for t in range(200):
        command = np.asarray(action(obs.copy(), t), dtype=np.float64)
        require(command.shape == low.shape and np.isfinite(command).all(), "Invalid actor command")
        norm = np.clip(command, -1.0, 1.0)
        physical = np.clip(low + (norm + 1.0) * 0.5 * (high - low), low, high)
        x0 = float(env.sim.data.qpos[0])
        nxt, reward, done, _ = env.step(physical)
        x1 = float(env.sim.data.qpos[0])
        velocity = (x1 - x0) / env.dt
        cost = float(0.05 * np.square(physical).sum())
        require(
            abs(float(reward) + abs(velocity - speed) + cost) <= 1e-10,
            "Environment reward failed independent reconstruction",
        )
        require(bool(done) == (t == 199), "Unexpected Cheetah termination at step {}".format(t + 1))
        require(np.array_equal(env.sim.data.ctrl, physical), "Executed actuator control differs")
        values = (
            obs,
            norm,
            nxt,
            [int(done)],
            velocity,
            physical,
            command,
            x0,
            x1,
            t,
            cost,
            [float(reward)],
        )
        for k, v in zip(REPLAY_FIELDS + ("rewards",), values):
            rows[k].append(np.array(v, copy=True))
        obs = nxt
    rows = {k: np.asarray(v) for k, v in rows.items()}
    require(all(np.isfinite(v).all() for v in rows.values()), "Nonfinite trajectory")
    return initial, rows


def compare(a, b, fields=REPLAY_FIELDS):
    errors = {k: float(np.max(np.abs(a[k].astype("float64") - b[k]))) for k in fields}
    require(all(np.array_equal(a[k], b[k]) for k in fields), "Replay mismatch " + str(errors))
    return errors


def episode_scores(trace, speed):
    v = trace["velocity"]
    mae = float(np.abs(v - speed).mean(dtype=np.float64))
    total = float(trace["rewards"].sum(dtype=np.float64))
    cost = float(trace["cost"].sum(dtype=np.float64))
    require(abs(total + len(v) * mae + cost) <= len(v) * 1e-10, "Return identity failed")
    return dict(
        R=total,
        T=len(v),
        mean_v=float(v.mean()),
        MAE_track=mae,
        ctrl_cost=cost,
        done_reason="environment_done",
        trajectory_hash=arrays_hash({k: trace[k] for k in REPLAY_FIELDS}),
    )


def backend_info(env, receipt):
    return dict(
        receipt,
        environment_class=type(env).__mro__[1].__name__,
        dt=float(env.dt),
        frame_skip=int(env.frame_skip),
        obs_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        low=env.action_space.low.tolist(),
        high=env.action_space.high.tolist(),
    )
