import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from behavior_shift.report import matched_returns, paired_geometry, publish
from behavior_shift.reuse import PAIRS
from encoder_crossover.storage import digest, read, sha256, write


class BehaviorShiftTests(unittest.TestCase):
    def test_sign_and_paired_geometry(self):
        scores = matched_returns(dict(J_LS=-40,J_LF=-70,J_HS=-65,J_HF=-45))
        self.assertEqual([scores[k] for k in ("A_L","A_H","A")],[30,20,25])
        z = np.repeat(np.arange(10.)[:,None,None,None],40,axis=1).reshape(10,2,20,1)
        z[::2,1] += .25
        z[1::2,1] += .5
        d,task,retrieval,row = paired_geometry(z)
        self.assertAlmostEqual(row["D_L"],.25)
        self.assertAlmostEqual(row["D_H"],.5)
        self.assertAlmostEqual(row["D_all_over_B"],paired_geometry(500*z)[3]["D_all_over_B"])
        # Fast points shifted by 0.5 land on the midpoint of neighboring slow centers.
        self.assertAlmostEqual(row["cross_retrieval"],.9)
        z[:,1] = z[:,0]
        self.assertEqual(paired_geometry(z)[3]["D_all"],0)
        flat = paired_geometry(np.ones_like(z))[3]
        self.assertIsNone(flat["D_all_over_B"])
        self.assertAlmostEqual(flat["cross_retrieval"],.1)

    @unittest.skipUnless(os.getenv("BEHAVIOR_SHIFT_FULL_FIXTURE")=="1","requires 2,400 mock rollouts")
    def test_full_reuse_and_missing_rows(self):
        from encoder_crossover.bank import build
        from encoder_crossover.evaluate import run
        from encoder_crossover.test_protocol import FixturePlant, fixture

        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"run"
            result = Path(tmp)/"result"
            root.mkdir()
            spec,entry = fixture(root)
            spec["methods"] = ["GENTLE"]
            shared = spec["plan"]["shared"]["cheetah-vel"]
            tasks = shared["task_payload"]
            for p,pair in enumerate(PAIRS):
                for offset,g in zip((10,15),pair):
                    tasks["tasks"][g]["velocity"] = float(p+offset)
            task_path = Path(shared["task_manifest.json"]["path"])
            write(task_path,tasks,replace=True)
            shared["task_manifest.json"]["sha256"] = sha256(task_path)
            dataset_path = Path(shared["dataset_manifest.json"]["path"])
            dataset = read(dataset_path)
            dataset["task_manifest_sha256"] = sha256(task_path)
            write(dataset_path,dataset,replace=True)
            shared["dataset_manifest.json"]["sha256"] = sha256(dataset_path)
            write(root/"tasks.json",dict(payload=tasks,pairs=PAIRS),replace=True)
            write(root/"registration.json",spec)
            write(root/"registration_hash.json",digest(spec))

            class Plant(FixturePlant):
                def reset_task(self,g):
                    super().reset_task(g)
                    self._goal_vel = tasks["tasks"][g]["velocity"]

            env = Plant()
            backend = dict(backend="unit_fixture",native_task_reconstruction_matches=True)
            for mode in ("calibration","smoke","formal"):
                build(root,spec,mode,env,backend)
                if mode!="calibration":
                    run(root,spec,mode,entry,env,backend)
            import csv
            meta = root/"formal/models/GENTLE/seed0/complete.json"
            original_hash = sha256(meta)
            self.assertFalse(publish(root,result,project=True))  # Seed 1 is unregistered in the fixture.
            coverage = read(result/"coverage.json")
            self.assertEqual([coverage[0][k] for k in ("embeddings","episodes","slow_fast_pairs")],[400,1200,600])
            self.assertTrue((result/"tsne/GENTLE/seed0/P3.png").is_file())
            self.assertEqual(len(list(csv.DictReader((result/"four_cells.csv").read_text().splitlines()))),300)
            (meta.parent/"episodes/P1-fast-00-0.npz").unlink()
            self.assertFalse(publish(root,result,project=True))
            coverage = read(result/"coverage.json")
            self.assertEqual([coverage[0][k] for k in ("status","episodes","slow_fast_pairs")],
                             ["incomplete",1198,598])
            self.assertEqual(sha256(meta),original_hash)

