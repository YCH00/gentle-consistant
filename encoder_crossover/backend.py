"""Instantiate the registered release Cheetah in an isolated worker namespace."""
import copy
import ctypes
import inspect
from importlib import metadata
import os
from pathlib import Path
import sys

from .native_common import isolated_rng
from .storage import ENV, digest, require, sha256, verified


def make_environment(plan, environment):
    require(environment == ENV, "Crossover requires the Cheetah reward-task backend")
    shared = plan["shared"][ENV]
    prep, tasks = shared["preparation_payload"], shared["task_payload"]
    directory = Path(os.environ.get("MUJOCO_PY_MJPRO_PATH", "")).resolve()
    require(
        directory.is_dir() and directory.name == "mjpro150",
        "Set MUJOCO_PY_MJPRO_PATH to the release mjpro150",
    )
    versions = {key: metadata.version(key) for key in ("gym", "mujoco-py")}
    require(
        all(v == prep["source"]["versions"][k] for k, v in versions.items()),
        "Gym/MuJoCo binding differs from release",
    )
    import gym
    import mujoco_py
    from mujoco_py.utils import discover_mujoco

    discovered = discover_mujoco()
    if isinstance(discovered, (tuple, list)):
        discovered = discovered[0]
    require(Path(discovered).resolve() == directory, "Loaded engine directory differs")
    query = getattr(getattr(mujoco_py, "functions", None), "mj_version", None)
    if not callable(query):
        query = getattr(getattr(mujoco_py, "cymj", None), "_mj_version", None)
    require(callable(query) and int(query()) == 150, "Loaded MuJoCo binding is not engine 150")
    libpath = directory / "bin/libmujoco150.so"
    lib = ctypes.CDLL(str(libpath))
    require(lib.mj_version() == 150, "Release library version differs")
    xml = Path(gym.__file__).parent / "envs/mujoco/assets/half_cheetah.xml"
    require(sha256(xml) == prep["backend"]["xml"]["sha256"], "Cheetah XML differs from the release")
    root = Path(plan["reference_root"]).resolve()
    refs = {Path(r["path"]).resolve(): r for r in plan["source_files"]}
    paths = [
        root / "rlkit/envs" / p for p in ("__init__.py", "half_cheetah_vel.py", "mujoco/half_cheetah.py")
    ]
    for path in paths:
        verified(refs[path])
    require(
        not any(s == "rlkit" or s.startswith("rlkit.") for s in sys.modules),
        "Create the release environment before importing any native model",
    )
    sys.path.insert(0, str(root))
    try:
        from rlkit.envs import ENVS

        native = ENVS[ENV]
        require(
            Path(inspect.getfile(native)).resolve() == paths[1]
            and Path(inspect.getfile(native.__base__)).resolve() == paths[2],
            "Placeholder or wrong registered Cheetah",
        )

        class ManifestEnvironment(native):
            def sample_tasks(self, num_tasks):
                require(num_tasks == len(tasks["tasks"]), "Invalid task count")
                return copy.deepcopy(tasks["tasks"])

        with isolated_rng(1337):
            env = ManifestEnvironment(n_tasks=len(tasks["tasks"]), max_episode_steps=200)
            native_tasks = native.sample_tasks(env, len(tasks["tasks"]))
    finally:
        sys.path.pop(0)
        # Keep the environment instance and its class globals. A different released
        # method may import a distinct rlkit package in this same worker.
        for name in list(sys.modules):
            if name == "rlkit" or name.startswith("rlkit."):
                del sys.modules[name]
    require(hasattr(env, "sim") and hasattr(env, "model"), "Real simulator required")
    receipt = dict(
        engine_version=150,
        engine_library=str(libpath),
        engine_library_sha256=sha256(libpath),
        versions=versions,
        xml_sha256=sha256(xml),
        xml_path=str(xml),
        reference_files={str(p): refs[p]["sha256"] for p in paths},
        native_task_reconstruction_matches=(digest(native_tasks) == digest(tasks["tasks"])),
        task_manifest_sha256=shared["task_manifest.json"]["sha256"],
    )
    return env, receipt
