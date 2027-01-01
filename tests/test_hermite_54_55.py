"""Check matched controls and actual schedules without MuJoCo or CUDA."""
import json
import unittest

from configs.default import default_config
from rlkit.torch.algo.schedules import training_decays
from run_hermite_49_50 import CONFIGS, jobs
from run_hermite_51_53 import PLAN as PREVIOUS
from run_hermite_54_55 import PLAN


def preset(group, env="cheetah-vel"):
    path = CONFIGS / group / (env + "-hermite.json")
    return json.loads(path.read_text(encoding="utf-8"))


class HermiteQueueTest(unittest.TestCase):
    def test_paired_seeds_and_unique_outputs(self):
        tasks = list(jobs(PLAN))
        expected = [
            ("cheetah-vel", "52b_bc_010", [2, 3]),
            ("cheetah-vel", "54_bc_010_linear", [0, 1, 2, 3]),
            ("cheetah-vel", "55a_bc_fixed_010", [0, 1]),
            ("cheetah-vel", "55b_bc_05_to_010", [0, 1]),
            ("cheetah-vel", "55c_bc_010_early", [0, 1]),
            ("ant-dir", "43_hermite_replay_tuned", [2, 3]),
            ("ant-dir", "53c_ant_linear", [2, 3]),
            ("hopper-rand-params", "53b_hopper_bc_05", [1, 3]),
        ]
        self.assertEqual([(cfg["env_name"], cfg["exp_name"], seed) for _, cfg, seed, _ in tasks],
                         [(env, name, s) for env, name, seeds in expected for s in seeds])
        logs = {log for _, _, _, log in tasks}
        self.assertEqual(len(logs), 18)
        for queue in (jobs(), jobs(PREVIOUS)):
            self.assertTrue(logs.isdisjoint(log for _, _, _, log in queue))

    def test_single_factor_changes(self):
        cases = {
            "54_bc_010_linear": dict(virtual_hermite_strength=0.0),
            "55a_bc_fixed_010": dict(bc_weight=0.1, bc_weight_decay_enabled=False),
            "55b_bc_05_to_010": dict(bc_weight=0.5),
            "55c_bc_010_early": dict(bc_weight_decay_start_itr=150, bc_weight_decay_end_itr=250),
        }
        for name, changes in cases.items():
            with self.subTest(group=name):
                expected = preset("52b_bc_010")
                expected["exp_name"] = name
                expected["algo_params"].update(changes)
                self.assertEqual(preset(name), expected)

        # Both rows of the 2 x 2 comparison must differ only in final alpha.
        for base, new in [("49b_bc_05", "52b_bc_010"), ("51_bc_05_linear", "54_bc_010_linear")]:
            expected = preset(base)
            expected["exp_name"] = new
            expected["algo_params"]["bc_weight_final"] = 0.1
            self.assertEqual(preset(new), expected)

    def test_ant_control_matches_original(self):
        expected = preset("40_hermite", "ant-dir")
        expected["exp_name"] = "43_hermite_replay_tuned"
        self.assertEqual(preset(expected["exp_name"], "ant-dir"), expected)
        expected["exp_name"] = "53c_ant_linear"
        expected["algo_params"]["virtual_hermite_strength"] = 0.0
        self.assertEqual(preset(expected["exp_name"], "ant-dir"), expected)

    def test_effective_schedules(self):
        # (initial alpha, first endpoint, second endpoint, final alpha)
        schedules = {
            "52b": (2.5, 250, 350, 0.1),
            "54": (2.5, 250, 350, 0.1),
            "55b": (0.5, 250, 350, 0.1),
            "55c": (2.5, 150, 250, 0.1),
            "53b": (2.5, 100, 200, 0.5),
        }
        fixed = {"55a": 0.1, "43": 2.5, "53c": 2.5}
        for _, cfg, _, _ in jobs(PLAN):
            group = cfg["exp_name"].split("_")[0]
            params = dict(default_config["algo_params"], **cfg["algo_params"])
            self.assertEqual((params["num_iterations"], params["num_train_steps_per_itr"]), (500, 400))
            decays = training_decays(params)
            if group in fixed:
                self.assertFalse(decays)
                self.assertEqual(params["bc_weight"], fixed[group])
                continue
            self.assertEqual(set(decays), {"bc_weight"})
            at = decays["bc_weight"]
            initial, start, end, final = schedules[group]
            self.assertEqual(at(0), initial)
            self.assertEqual(at(start), initial)
            self.assertAlmostEqual(at(start + 25), initial * 0.75 + final * 0.25)
            self.assertEqual(at(end), final)
            self.assertEqual(at(499), final)
