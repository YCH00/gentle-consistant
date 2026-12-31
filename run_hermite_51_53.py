"""Launch the paired Hermite comparisons using the existing per-GPU queue."""
from run_hermite_49_50 import CONFIGS, main


PLAN = CONFIGS / "queues" / "hermite_51_53.json"


if __name__ == "__main__":
    main(PLAN)
