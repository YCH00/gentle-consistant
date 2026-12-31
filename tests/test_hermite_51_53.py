"""Validate the paired queue without requiring CUDA, MuJoCo or training data."""
import json
import unittest

from configs.default import default_config
from rlkit.torch.algo.schedules import training_decays
from run_hermite_49_50 import CONFIGS, jobs
from run_hermite_51_53 import PLAN


class HermiteQueueTest(unittest.TestCase):
    def test_pairings_and_only_intended_changes(self):
        vel, hopper, ant = "cheetah-vel", "hopper-rand-params", "ant-dir"
        bc, replay = "49b_bc_05", "43_hermite_replay_tuned"
        early = dict(bc_weight_decay_enabled=True, bc_weight_decay_start_itr=100,
                     bc_weight_decay_end_itr=200)
        cases = [
            (vel, bc, bc, [2, 3], {}),
            (vel, "51_bc_05_linear", bc, [0, 1, 2, 3], dict(virtual_hermite_strength=0.0)),
            (vel, "52a_bc_025", bc, [0, 1], dict(bc_weight_final=0.25)),
            (vel, "52b_bc_010", bc, [0, 1], dict(bc_weight_final=0.1)),
            (vel, "52c_bc_fixed_05", bc, [0, 1], dict(bc_weight=0.5, bc_weight_decay_enabled=False)),
            (hopper, "53a_hopper_bc_15", replay, [0, 2], dict(early, bc_weight_final=1.5)),
            (hopper, "53b_hopper_bc_05", replay, [0, 2], dict(early, bc_weight_final=0.5)),
            (ant, "53c_ant_linear", "40_hermite", [0, 1], dict(virtual_hermite_strength=0.0)),
        ]
        tasks = list(jobs(PLAN))
        self.assertEqual(len({log for _, _, _, log in tasks}), 18)
        expected = []
        for env, group, base, seeds, changes in cases:
            path = CONFIGS / base / (env + "-hermite.json")
            cfg = json.loads(path.read_text(encoding="utf-8"))
            cfg["exp_name"] = group
            cfg["algo_params"].update(changes)
            expected.extend((cfg, seed) for seed in seeds)
        self.assertEqual([(cfg, seed) for _, cfg, seed, _ in tasks], expected)
        self.assertTrue({log for _, _, _, log in tasks}.isdisjoint(log for _, _, _, log in jobs()))

    def test_effective_bc_schedule(self):
        for _, cfg, _, _ in jobs(PLAN):
            group = cfg["exp_name"].split("_")[0]
            params = dict(default_config["algo_params"], **cfg["algo_params"])
            decays = training_decays(params)
            if group in ("52c", "53c"):
                self.assertFalse(decays)
                self.assertEqual(params["bc_weight"], 0.5 if group == "52c" else 2.5)
                continue
            self.assertEqual(set(decays), {"bc_weight"})
            at = decays["bc_weight"]
            start = 100 if group in ("53a", "53b") else 250
            final = params["bc_weight_final"]
            self.assertEqual(at(start), 2.5)
            self.assertAlmostEqual(at(start + 50), (2.5 + final) / 2)
            self.assertEqual(at(start + 100), final)
            self.assertEqual(at(499), final)
