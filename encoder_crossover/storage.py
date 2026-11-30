"""Atomic, content-checked artifacts. Each quartet is a single resumable unit."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(ref):
    path = Path(ref["path"])
    require(sha256(path) == ref["sha256"], "Input hash mismatch: " + str(path))
    return path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, writer, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as tmp:
        name = Path(tmp.name)
        try:
            writer(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            name.unlink()
            raise
    try:
        if replace:
            os.replace(str(name), str(path))
        else:
            try:
                os.link(str(name), str(path))
            except FileExistsError:
                if sha256(name) != sha256(path):
                    conflict = path.with_name(path.name + ".conflict-" + uuid.uuid4().hex)
                    os.replace(str(name), str(conflict))
                    raise ValueError("Conflicting artifacts: {} and {}".format(path, conflict))
    finally:
        if name.exists():
            name.unlink()


def write(path, value, replace=False):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode()
    atomic(path, lambda f: f.write(data), replace)


def array_hash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(encoded([a.dtype.str, list(a.shape)]) + a.tobytes()).hexdigest()


def arrays_hash(arrays):
    return digest({k: array_hash(v) for k, v in arrays.items()})


def pack(path, meta, arrays):
    for k, v in arrays.items():
        require(np.isfinite(v).all(), "Non-finite " + k)
    manifest = dict(meta=meta, arrays_hash=arrays_hash(arrays))
    manifest["checksum"] = digest(manifest)
    atomic(
        path,
        lambda f: np.savez_compressed(f, manifest=np.frombuffer(encoded(manifest), dtype="u1"), **arrays),
    )


def unpack(path):
    with np.load(str(path), allow_pickle=False) as f:
        manifest = json.loads(f["manifest"].tobytes().decode())
        arrays = {k: f[k] for k in f.files if k != "manifest"}
    checksum = manifest.pop("checksum")
    require(
        checksum == digest(manifest) and manifest["arrays_hash"] == arrays_hash(arrays),
        "Invalid artifact checksum: " + str(path),
    )
    return manifest["meta"], arrays


class Seeds:
    def __init__(self, protocol, master=5301):
        self.protocol, self.master = protocol, master
        self.mapping = {}

    def __call__(self, purpose, *indices):
        key = [self.protocol, self.master, purpose, *indices]
        number = int.from_bytes(hashlib.sha256(encoded(key)).digest()[:4], "big")
        require(self.mapping.setdefault(str(number), key) == key, "RNG seed collision: " + str(key))
        return number


def task_pairs(tasks):
    require(
        tasks["environment"] == "cheetah-vel"
        and tasks["horizon"] == 200
        and len(tasks["tasks"]) == 20
        and sorted(tasks["train_tasks"] + tasks["eval_tasks"]) == list(range(20))
        and len(tasks["eval_tasks"]) == 10,
        "Expected ten seen and ten unseen Cheetah tasks",
    )
    speed = [float(t["velocity"]) for t in tasks["tasks"]]
    require(np.isfinite(speed).all(), "Invalid target speed")
    ordered = sorted(tasks["eval_tasks"], key=speed.__getitem__)
    require(len(set(speed[g] for g in ordered)) == 10, "Indistinguishable targets")
    return list(zip(ordered[:5], ordered[5:]))


def budget(mode):
    return (2, 1) if mode == "smoke" else (20, 3)


STYLES = ("slow", "fast")
ENV = "cheetah-vel"
PROTOCOL = "encoder-crossover-v1"
