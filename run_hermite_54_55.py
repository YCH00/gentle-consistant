"""Queue Cheetah-Vel comparisons and the remaining Ant-Dir and Hopper seeds."""
from run_hermite_49_50 import CONFIGS, main


PLAN = CONFIGS / "queues" / "hermite_54_55.json"


if __name__ == "__main__":
    main(PLAN)
