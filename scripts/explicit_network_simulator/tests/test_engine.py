import unittest

from codes.scripts.explicit_network_simulator import simulate


class ExplicitEngineTests(unittest.TestCase):
    def run_small_simulation(self, seed):
        return simulate(
            degrees=[0.5, 1.25, 2.5],
            lambda_plus=[0.0, 0.0, 0.0],
            lambda_minus=[0.0, 0.0, 0.0],
            behaviour_reduced=[0, 0, 0],
            vaccination_first=[],
            vaccination_second=[],
            imports=[],
            parameters={
                "I0": 1,
                "scale_E": 0.0,
                "network_warmup": 0.0,
                "return_rate": 0.0,
                "record_events": True,
                "record_transmissions": True,
            },
            beta=0.0,
            gamma=10.0,
            diagnosis_rate=0.0,
            end_time=2.0,
            seed=seed,
        )

    def test_seeded_run_is_reproducible_with_fractional_degree_values(self):
        first = self.run_small_simulation(47)
        second = self.run_small_simulation(47)
        self.assertEqual(first["events"], second["events"])
        self.assertEqual(first["trajectory"], second["trajectory"])
        self.assertEqual(first["transmissions"], second["transmissions"])
        self.assertTrue(any(event[1] == 7 for event in first["events"]))
        self.assertIn(first["events"][0][4], {0.5, 1.25, 2.5})

    def test_seed_incubation_has_one_week_mean_with_shape_one(self):
        seed_count = 600
        result = simulate(
            degrees=[1.0] * (seed_count + 100),
            lambda_plus=[0.0] * (seed_count + 100),
            lambda_minus=[0.0] * (seed_count + 100),
            behaviour_reduced=[0] * (seed_count + 100),
            vaccination_first=[],
            vaccination_second=[],
            imports=[],
            parameters={
                "I0": seed_count,
                "scale_E": 1.0,
                "network_warmup": 0.0,
                "return_rate": 0.0,
                "record_events": True,
            },
            beta=0.0,
            gamma=0.001,
            diagnosis_rate=0.0,
            end_time=10.0,
            seed=123,
            seed_degrees=[6.0] * (seed_count + 100),
        )

        incubation_times = [
            event[0]
            for event in result["events"]
            if event[1] == 6 and event[0] > 0.0
        ]
        self.assertEqual(len(incubation_times), seed_count // 2)
        self.assertAlmostEqual(sum(incubation_times) / len(incubation_times), 1.0, delta=0.15)

    def test_event_recording_can_be_disabled_without_losing_trajectory(self):
        result = simulate(
            degrees=[1.0, 1.0],
            lambda_plus=[0.0, 0.0],
            lambda_minus=[0.0, 0.0],
            behaviour_reduced=[0, 0],
            vaccination_first=[],
            vaccination_second=[],
            imports=[],
            parameters={
                "I0": 0,
                "network_warmup": 0.0,
                "record_events": False,
                "record_transmissions": False,
            },
            beta=0.0,
            gamma=1.0,
            diagnosis_rate=0.0,
            end_time=1.5,
            seed=8,
        )
        self.assertEqual(result["events"], [])
        self.assertEqual(result["transmissions"], [])
        self.assertEqual(result["trajectory"][-1][0], 1.5)

    def test_single_agent_does_not_generate_self_contact_events(self):
        result = simulate(
            degrees=[1.0],
            lambda_plus=[100.0],
            lambda_minus=[0.0],
            behaviour_reduced=[0],
            vaccination_first=[],
            vaccination_second=[],
            imports=[],
            parameters={
                "I0": 0,
                "network_warmup": 100.0,
                "max_events": 1,
                "record_network_events": True,
            },
            beta=0.0,
            gamma=1.0,
            diagnosis_rate=0.0,
            end_time=1.0,
            seed=15,
        )
        self.assertEqual(result["final_edge_count"], 0)
        self.assertEqual(result["network_events"], [])

    def test_initial_infections_are_seeded_only_above_raw_degree_threshold(self):
        result = simulate(
            degrees=[0.1, 0.2, 0.3],
            lambda_plus=[0.0, 0.0, 0.0],
            lambda_minus=[0.0, 0.0, 0.0],
            behaviour_reduced=[0, 0, 0],
            vaccination_first=[],
            vaccination_second=[],
            imports=[],
            parameters={
                "I0": 2,
                "initial_seed_min_degree": 5.0,
                "network_warmup": 0.0,
                "record_events": True,
            },
            beta=0.0,
            gamma=1.0,
            diagnosis_rate=0.0,
            end_time=1.0,
            seed=19,
            seed_degrees=[5.0, 6.0, 9.0],
        )
        initial_infections = [
            event for event in result["events"] if event[0] == 0.0 and event[1] == 1
        ]

        self.assertEqual(len(initial_infections), 2)
        self.assertTrue(all(event[2] in {1, 2} for event in initial_infections))

    def test_infection_requires_and_uses_an_active_explicit_edge(self):
        result = simulate(
            degrees=[1.0, 1.0],
            lambda_plus=[20.0, 20.0],
            lambda_minus=[0.0, 0.0],
            behaviour_reduced=[0, 0],
            vaccination_first=[],
            vaccination_second=[],
            imports=[],
            parameters={
                "I0": 1,
                "scale_E": 0.0,
                "network_warmup": 1.0,
                "max_events": 10000,
                "record_events": True,
                "record_transmissions": True,
                "record_network_events": True,
            },
            beta=1000.0,
            gamma=0.001,
            diagnosis_rate=0.0,
            end_time=1.0,
            seed=31,
        )
        self.assertTrue(result["transmissions"])
        self.assertTrue(any(event[1] == 1 and event[0] < 0 for event in result["network_events"]))

    def test_diagnosis_immediately_removes_all_incident_edges(self):
        result = simulate(
            degrees=[1.0] * 4,
            lambda_plus=[100.0] * 4,
            lambda_minus=[0.01] * 4,
            behaviour_reduced=[0] * 4,
            vaccination_first=[],
            vaccination_second=[],
            imports=[],
            parameters={
                "I0": 2,
                "network_warmup": 0.1,
                "diagnosis_behaviour_factor": 0.0,
                "record_events": True,
                "record_network_events": True,
            },
            beta=0.0,
            gamma=0.001,
            diagnosis_rate=1_000_000.0,
            end_time=1.0,
            seed=81,
            seed_degrees=[6.0] * 4,
        )

        diagnosis = next(event for event in result["events"] if event[1] == 8)
        diagnosis_time, _, diagnosed_agent = diagnosis[:3]
        active_edges = set()
        removed_at_diagnosis = set()
        for event_time, event_type, first, second in result["network_events"]:
            edge = (min(first, second), max(first, second))
            if event_time < diagnosis_time:
                if event_type == 1:
                    active_edges.add(edge)
                else:
                    active_edges.discard(edge)
            elif event_time == diagnosis_time and event_type == -1:
                removed_at_diagnosis.add(edge)

        incident_before_diagnosis = {
            edge for edge in active_edges if diagnosed_agent in edge
        }
        self.assertGreaterEqual(len(incident_before_diagnosis), 2)
        self.assertEqual(removed_at_diagnosis, incident_before_diagnosis)


if __name__ == "__main__":
    unittest.main()
