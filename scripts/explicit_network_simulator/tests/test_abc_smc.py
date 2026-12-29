import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from codes.scripts.explicit_network_simulator import abc_smc, runner


class AbcSmcTests(unittest.TestCase):
    def test_defaults_to_original_training_cutoff(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "samples.csv"
            pd.DataFrame({
                "beta": [1.0],
                "gamma": [0.5],
                "seed": [42],
            }).to_csv(input_path, index=False)
            arguments = [
                "0", "1", "model1", "samples", "--input", str(input_path)
            ]

            with patch.object(runner, "main") as run:
                abc_smc.main(arguments)

        forwarded = run.call_args.args[0]
        cutoff_index = forwarded.index("--case-cutoff")
        self.assertEqual(forwarded[cutoff_index + 1], "2022-10-31")

    def test_requires_beta_gamma_and_seed_columns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / "samples.csv"
            pd.DataFrame({"beta": [1.0], "seed": [42]}).to_csv(
                input_path, index=False
            )
            arguments = [
                "0", "1", "model1", "samples", "--input", str(input_path)
            ]

            with self.assertRaisesRegex(ValueError, "gamma"):
                abc_smc.main(arguments)

    def test_runner_calculates_weekly_and_cumulative_distances(self):
        runner._initialize_worker({
            "fixed_parameters": {"I0": 0, "scale_E": 1.0, "network_warmup": 0.0},
            "parameter_columns": {},
            "diagnosis_rate": 0.0,
            "final_run": False,
            "record_network_events": False,
            "degrees": np.array([1.0, 1.0]),
            "lambda_plus": np.array([0.0, 0.0]),
            "lambda_minus": np.array([0.0, 0.0]),
            "behaviour_reduced": np.array([0, 0]),
            "vaccination_first": np.array([0, 0]),
            "vaccination_second": np.array([0, 0]),
            "imports": np.array([0, 0]),
            "seed_degrees": np.array([6.0, 6.0]),
            "horizon": 2,
            "observed": np.array([1, 2]),
        })

        index, weekly, cumulative, _ = runner._run_sample(
            (0, {"beta": 0.0, "gamma": 1.0, "seed": 123})
        )

        self.assertEqual(index, 0)
        self.assertAlmostEqual(weekly, math.sqrt(5.0))
        self.assertAlmostEqual(cumulative, math.sqrt(10.0))

    def test_final_run_writes_all_disease_events_separately_from_network_events(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            fake_result = {
                "events": [
                    (1.0, 8, 2, -1, 0.5, 1),
                    (2.0, 13, 3, -1, 0.5, 0),
                    (3.0, 16, 2, -1, 0.5, 1),
                ],
                "transmissions": [],
                "trajectory": [(0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)],
                "network_events": [(1.0, -1, 2, 3)],
            }
            context = {
                "fixed_parameters": {"I0": 0},
                "parameter_columns": {},
                "diagnosis_rate": 0.0,
                "final_run": True,
                "record_network_events": True,
                "output_directory": output_directory,
                "degrees": np.array([0.5, 0.5]),
                "lambda_plus": np.array([0.0, 0.0]),
                "lambda_minus": np.array([0.0, 0.0]),
                "behaviour_reduced": np.array([0, 0]),
                "vaccination_first": np.array([0]),
                "vaccination_second": np.array([0]),
                "imports": np.array([0]),
                "seed_degrees": np.array([6.0, 6.0]),
                "horizon": 1,
            }
            runner._initialize_worker(context)
            with patch.object(runner, "simulate", return_value=fake_result):
                runner._run_sample(
                    (0, {"beta": 0.1, "gamma": 0.5, "seed": 12})
                )

            disease_log = pd.read_csv(output_directory / "result_0.csv")
            network_log = pd.read_csv(output_directory / "network_events_0.csv")

        self.assertEqual(list(disease_log.columns), ["time", "event", "degree", "inf_id"])
        self.assertEqual(disease_log["event"].tolist(), [8, 13, 16])
        self.assertEqual(list(network_log.columns), ["time", "event", "first", "second"])
        self.assertEqual(network_log["event"].tolist(), [-1])


if __name__ == "__main__":
    unittest.main()
