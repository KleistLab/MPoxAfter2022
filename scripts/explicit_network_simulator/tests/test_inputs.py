import unittest

import numpy as np
import pandas as pd

from codes.scripts.explicit_network_simulator.common import (
    CODE_ROOT,
    load_population,
    load_simulation_inputs,
)


class ExplicitInputTests(unittest.TestCase):
    def test_population2_matches_active_population_and_initial_behavior(self):
        population_path = CODE_ROOT / "data" / "mpox_2022_paper" / "population.csv"
        active_path = CODE_ROOT / "data" / "mpox_2022_paper" / "population2.csv"
        source = pd.read_csv(population_path)
        active = source.loc[
            source["SEX_PARTNERS_MALE_ANAL_UNCODED"] > 0
        ].reset_index(drop=True)
        loaded = load_population(active_path)
        active_input = pd.read_csv(active_path)

        np.testing.assert_array_equal(
            active["SEX_PARTNERS_MALE_ANAL_UNCODED"].to_numpy(),
            active_input["SEX_PARTNERS_MALE_ANAL_UNCODED"].to_numpy(),
        )
        np.testing.assert_array_equal(
            active["MPX_VERHALTEN_REDUCED"].astype(bool).to_numpy(),
            loaded["behaviour_reduced"].astype(bool),
        )

    def test_vaccination_timeline_is_scaled_to_active_population(self):
        inputs = load_simulation_inputs("model1")
        scale = 1.0 - inputs["fixed_parameters"]["share0"]
        full_population = pd.read_csv(
            CODE_ROOT / "data" / "mpox_2022_paper" / "population.csv"
        )
        active_share = np.count_nonzero(
            full_population["SEX_PARTNERS_MALE_ANAL_UNCODED"].to_numpy() > 0
        ) / len(full_population)
        self.assertAlmostEqual(scale, active_share)
        expected_first = np.rint(
            inputs["cases"]["first_dosis"].fillna(0).to_numpy(dtype=float)
            * scale
        ).astype(int)
        expected_second = np.rint(
            inputs["cases"]["second_dosis"].fillna(0).to_numpy(dtype=float)
            * scale
        ).astype(int)

        np.testing.assert_array_equal(inputs["vaccination_first"], expected_first)
        np.testing.assert_array_equal(inputs["vaccination_second"], expected_second)

    def test_training_cutoff_matches_original_stochastic_model(self):
        inputs = load_simulation_inputs("model1", case_cutoff="2022-10-31")

        self.assertEqual(inputs["horizon"], 27)
        self.assertEqual(inputs["cases"]["start_date_week"].max(), "2022-10-31")
        self.assertEqual(int(inputs["observed"].sum()), 1658)


if __name__ == "__main__":
    unittest.main()
