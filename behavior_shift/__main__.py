"""Audit and report the fixed-goal, slow/fast Cheetah-Vel comparison."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import uuid

from encoder_crossover.storage import require, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("report", "recover"):
        cmd = subs.add_parser(name)
        cmd.add_argument("--run", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        if name == "report":
            cmd.add_argument("--no-tsne", action="store_true", help="Tables and return figure only")
        else:
            cmd.add_argument("--method", required=True)
            cmd.add_argument("--seed", required=True, type=int, choices=range(4))
    args = parser.parse_args()
    root, out = args.run.resolve(), args.out.resolve()
    require(out != root and root not in out.parents, "Choose an output directory outside the source run")
    receipt = dict(
        command=[sys.executable, "-m", "behavior_shift", *sys.argv[1:]],
        started_utc=datetime.now(timezone.utc).isoformat(),
    )
    try:
        if args.command == "report":
            from .report import publish

            ok = publish(root, out, project=not args.no_tsne)
            print("Coverage:", out / "coverage.csv")
        else:
            from .recover import recover

            recover(root, out, args.method, args.seed)
            ok = True
        receipt["status"] = "complete" if ok else "incomplete"
        return 0 if ok else 2
    except Exception as exc:
        receipt.update(status="failed", error=str(exc))
        raise
    finally:
        write(out / "commands" / (uuid.uuid4().hex + ".json"), receipt)


if __name__ == "__main__":
    sys.exit(main())
