import unittest

import numpy as np

from simulator import HASMeanFieldSimulator
from simulator import _FenwickSampler
from abc_smc import diagnosis_distances


def parameters(**overrides):
    result = {
        "I0": 0,
        "scale_E": 0.1,
        "scale_I": 0.1,
        "dpsi": 1.0,
        "ve": 0.0,
        "ve_I": 0.0,
        "brf": 1.0,
        "return_rate": 0.0,
        "long_mpox_prob": 0.0,
        "x01": 80,
        "x02": 673,
        "x0inf": 1500,
        "f1": 0.89,
        "f2": 0.94,
        "delta_s": 0.23,
        "delta_l": 0.0028,
        "ic50": 23.98,
    }
    result.update(overrides)
    return result


class HASMeanFieldSimulatorTests(unittest.TestCase):
    def make_simulator(self, params=None):
        return HASMeanFieldSimulator(
            degrees=np.array([5, 5, 5]),
            lambda_plus=np.ones(3),
            lambda_minus=np.zeros(3),
            parameters=params or parameters(),
            rng=np.random.default_rng(7),
        )

    def test_edge_transition_uses_analytic_probability(self):
        sim = self.make_simulator()
        probability = sim._transition_edge(False, np.log(2), 1.0, 1.0)
        self.assertAlmostEqual(probability, 0.375)
        self.assertEqual(sim._transition_edge(False, 10, 0, 1), 0)

    def test_dynamic_weighted_sampler_updates_and_samples(self):
        sampler = _FenwickSampler([0, 2, 0, 3])
        self.assertEqual(sampler.total, 5)
        self.assertEqual(sampler.sample(0.0), 1)
        self.assertEqual(sampler.sample(0.5), 3)
        sampler.set(1, 0)
        sampler.set(2, 4)
        self.assertEqual(sampler.total, 7)
        self.assertEqual(sampler.sample(0.1), 2)

    def test_initial_behaviour_reduction_scales_edge_formation_rate(self):
        sim = HASMeanFieldSimulator(
            degrees=np.array([5, 5]),
            lambda_plus=np.ones(2),
            lambda_minus=np.zeros(2),
            parameters=parameters(brf=0.2),
            behaviour_reduced=np.array([True, False]),
        )
        self.assertAlmostEqual(sim.agents[0].lambda_plus, 0.2)
        self.assertAlmostEqual(sim.agents[1].lambda_plus, 1.0)

    def test_infection_logs_individual_and_reinfection_event(self):
        sim = self.make_simulator()
        sim.initialize_reaction_dict(diag=0.0)
        sim.initialize()
        sim.agents[1].infectiousness = 1.0
        sim.agents[1].infection_id = 1
        sim._set_status(sim.agents[0], "S2I")
        sim._set_status(sim.agents[1], "I1")
        sim.simulate(beta=100.0, diag=0.0, T=1.0)
        reinfections = [row for row in sim.result_df if row[1] == 3]
        self.assertTrue(reinfections)
        self.assertEqual(reinfections[0][2], 0)
        self.assertAlmostEqual(
            sim._target_sampler.total,
            sum(sim._target_weight(agent) for agent in sim.agents),
        )
        self.assertAlmostEqual(
            sim._infectious_sampler.total,
            sum(sim._infectious_weight(agent) for agent in sim.agents),
        )

    def test_immune_waning_releases_reinfection_susceptibility(self):
        sim = self.make_simulator()
        sim.initialize_reaction_dict(diag=0.0)
        sim.initialize()
        agent = sim.agents[0]
        agent.infection_id = 9
        sim._set_status(agent, "RI")
        sim._push(0, 16, agent.id, agent.infection_id)
        sim.simulate(beta=0, diag=0, T=0.1)
        self.assertEqual(agent.status, "S2I")
        self.assertTrue(any(row[1] == 16 and row[2] == 0 for row in sim.result_df))

    def test_incubation_and_recovery_run_through_event_queue(self):
        sim = self.make_simulator(parameters(I0=1, scale_E=0, scale_I=0))
        sim.initialize_reaction_dict(diag=0.0)
        sim.simulate(beta=0, diag=0, T=0.1)
        self.assertTrue(any(row[1] == 6 for row in sim.result_df))
        self.assertTrue(any(row[1] == 7 for row in sim.result_df))

    def test_import_event_adds_force_then_infects_immediately(self):
        sim = self.make_simulator(parameters(scale_I=10))
        sim.initialize_reaction_dict(diag=0.1)
        sim.initialize_imports([1])
        sim.simulate(beta=100, diag=0.1, T=0.5)
        self.assertTrue(any(row[1] == 18 for row in sim.result_df))
        imported = [row for row in sim.result_df if row[1] in (101, 102, 103, 104)]
        self.assertTrue(imported)
        self.assertEqual(sim.imports, 0)
        self.assertIn(sim.agents[imported[0][2]].status, ("I1", "D"))

    def test_abc_diagnosis_distances_match_weekly_and_cumulative_counts(self):
        events = [[0.2, 8, 0, 1], [1.4, 12, 1, 2]]
        weekly, cumulative = diagnosis_distances(events, [1, 0, 1], 3)
        self.assertAlmostEqual(weekly, np.sqrt(2))
        self.assertAlmostEqual(cumulative, 1.0)

    def test_distance_mode_tracks_diagnoses_without_retaining_all_events(self):
        sim = HASMeanFieldSimulator(
            [5, 5, 5],
            [1, 1, 1],
            [0, 0, 0],
            parameters(I0=1, scale_E=0.1, scale_I=10),
            rng=np.random.default_rng(12),
            record_events=False,
        )
        sim.initialize_reaction_dict(diag=1000)
        sim.simulate(beta=0, diag=1000, T=1)
        self.assertEqual(sim.result_df, [])
        self.assertTrue(sim.diagnosis_times)
        self.assertGreater(sim.event_count, 0)

    def test_reset_reuses_agents_without_changing_seeded_run(self):
        params = parameters(I0=1)
        sim = self.make_simulator(params)
        sim.initialize_reaction_dict(0.1)
        sim.simulate(beta=0.1, diag=0.1, T=2)
        sim.reset(parameters=params, rng=np.random.default_rng(99))
        sim.initialize_reaction_dict(0.1)
        reused_result = list(sim.simulate(beta=0.1, diag=0.1, T=2))

        fresh = self.make_simulator(params)
        fresh.rng = np.random.default_rng(99)
        fresh.initialize_reaction_dict(0.1)
        fresh_result = fresh.simulate(beta=0.1, diag=0.1, T=2)
        self.assertEqual(reused_result, fresh_result)

    def test_time_dependent_diagnosis_rate_updates_only_with_diagnoses(self):
        sim = self.make_simulator(parameters(time_dependent_diagnosis=True))
        sim.initialize_reaction_dict(2.0)
        sim.simulate(beta=0, diag=2.0, T=0.01)
        sim.diagnosed_count = 100
        sim._update_diagnosis_rate()
        self.assertAlmostEqual(sim.diag, 0.25)


if __name__ == "__main__":
    unittest.main()
