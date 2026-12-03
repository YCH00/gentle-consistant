"""Apply the reviewed two-file UNICORN correction to an existing experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.chmod(f.name, path.stat().st_mode if path.exists() else 0o644)
    os.replace(f.name, path)


def repair(repo, run, bundle):
    original = json.loads((run / "implementation.json").read_bytes())
    corrected = dict(original)
    pending = {}
    files = {p.name: p for p in (repo / "encoder_crossover").glob("*.py")}
    if files.keys() != original.keys():
        raise ValueError("Package file list differs from registration")
    for name, path in files.items():
        data = path.read_bytes()
        if name not in ("adapters.py", "resources.py"):
            if sha(data) != original[name]:
                raise ValueError("Unrelated source change: " + name)
            continue
        old = (bundle / "before" / name).read_bytes().replace(b"\r\n", b"\n")
        new = (bundle / "after" / name).read_bytes().replace(b"\r\n", b"\n")
        if sha(old) != original[name]:
            old, new = old.replace(b"\n", b"\r\n"), new.replace(b"\n", b"\r\n")
        if sha(old) != original[name] or data not in (old, new):
            raise ValueError("Unrecognized source revision: " + name)
        corrected[name] = sha(new)
        if data != new:
            pending[path] = new
    receipt = dict(original=original, corrected=corrected, scope="UNICORN SS+TD3+BC identity check")
    target = run / "unicorn-td3bc-fix.json"
    if target.exists() and json.loads(target.read_bytes()) != receipt:
        raise ValueError("Existing correction receipt differs")
    for path, data in pending.items():
        replace(path, data)
    if not target.exists():
        replace(target, json.dumps(receipt, indent=2).encode())
    print("UNICORN correction verified for", run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    repair(args.repo, args.run, Path(__file__).resolve().parent)
