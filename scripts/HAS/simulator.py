"""Agent-based mpox simulator using HAS dynamic edge sampling.

The event identifiers and degree-based result rows match
``stochastic_model/full_model.py``.
"""

import heapq
import itertools
from math import exp, log10

import numpy as np


class _FenwickSampler:
    """Dynamic weighted sampler with O(log N) updates and draws."""

    def __init__(self, weights):
        values = np.asarray(weights, dtype=float)
        self.values = values.copy()
        self.tree = np.zeros(len(values) + 1, dtype=float)
        self._indices = np.arange(1, len(values) + 1)
        self._starts = self._indices - (self._indices & -self._indices)
        self._prefix = np.empty(len(values) + 1, dtype=float)
        self._prefix_values = np.empty(len(values), dtype=float)
        self._rebuild()

    def _rebuild(self):
        self._prefix[0] = 0.0
        np.cumsum(self.values, out=self._prefix[1:])
        np.take(self._prefix, self._indices, out=self.tree[1:])
        np.take(self._prefix, self._starts, out=self._prefix_values)
        np.subtract(self.tree[1:], self._prefix_values, out=self.tree[1:])
        self.total = float(self._prefix[-1])

    def replace_all(self, weights):
        values = np.asarray(weights, dtype=float)
        if values.shape != self.values.shape:
            raise ValueError("replacement sampler weights must have the same shape")
        np.copyto(self.values, values)
        self._rebuild()

    def clear(self):
        self.values.fill(0.0)
        self._rebuild()

    def set(self, index, value):
        value = float(value)
        delta = value - self.values[index]
        if delta == 0:
            return
        self.values[index] = value
        self.total += delta
        cursor = index + 1
        while cursor < len(self.tree):
            self.tree[cursor] += delta
            cursor += cursor & -cursor

    def sample(self, unit_interval_draw):
        """Return the index selected by a draw in [0, 1)."""
        target = unit_interval_draw * self.total
        index = 0
        bit = 1 << (len(self.values).bit_length() - 1)
        while bit:
            candidate = index + bit
            if candidate < len(self.tree) and self.tree[candidate] <= target:
                target -= self.tree[candidate]
                index = candidate
            bit >>= 1
        return index


class Agent:
    __slots__ = (
        "id", "degree", "lambda_plus", "lambda_minus", "status", "infection_id",
        "infection_round", "infectiousness", "behaviour_reduced", "ever_immunized",
        "infection_time", "infection_source",
    )

    def __init__(
        self,
        agent_id,
        degree,
        lambda_plus,
        lambda_minus,
        status="S",
        infection_id=0,
        infection_round=0,
        infectiousness=0.0,
        behaviour_reduced=False,
        ever_immunized=False,
        infection_time=0.0,
        infection_source=-1,
    ):
        self.id = agent_id
        self.degree = degree
        self.lambda_plus = lambda_plus
        self.lambda_minus = lambda_minus
        self.status = status
        self.infection_id = infection_id
        self.infection_round = infection_round
        self.infectiousness = infectiousness
        self.behaviour_reduced = behaviour_reduced
        self.ever_immunized = ever_immunized
        self.infection_time = infection_time
        self.infection_source = infection_source


class HASMeanFieldSimulator:
    """Combine the mean-field disease/event model with HAS agent-level edges.

    ``lambda_plus`` and ``lambda_minus`` are per-agent edge-rate parameters.
    Infection propensities use the pairwise stationary edge probability, and
    pair acceptance follows HAS's leaped-rejection edge check.
    """

    def __init__(
        self,
        degrees,
        lambda_plus,
        lambda_minus,
        parameters,
        *,
        behaviour_reduced=None,
        vaccinated=None,
        vacc1_t=None,
        vacc2_t=None,
        warm_up=0.0,
        rng=None,
        record_events=True,
    ):
        self.degrees = np.asarray(degrees, dtype=int).copy()
        self.lambda_plus = np.asarray(lambda_plus, dtype=float).copy()
        self.lambda_minus = np.asarray(lambda_minus, dtype=float).copy()
        if self.degrees.ndim != 1 or len(self.degrees) == 0:
            raise ValueError("degrees must be a non-empty one-dimensional array")
        if self.lambda_plus.shape != self.degrees.shape or self.lambda_minus.shape != self.degrees.shape:
            raise ValueError("degrees, lambda_plus, and lambda_minus must have equal lengths")
        if np.any(self.degrees < 0) or np.any(self.lambda_plus < 0) or np.any(self.lambda_minus < 0):
            raise ValueError("degrees and edge rates must be non-negative")

        self.parameters = dict(parameters)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.warm_up = float(warm_up)
        reduced = np.zeros(len(self.degrees), dtype=bool) if behaviour_reduced is None else np.asarray(behaviour_reduced, dtype=bool)
        initially_vaccinated = np.zeros(len(self.degrees), dtype=bool) if vaccinated is None else np.asarray(vaccinated, dtype=bool)
        if reduced.shape != self.degrees.shape or initially_vaccinated.shape != self.degrees.shape:
            raise ValueError("behaviour_reduced and vaccinated must match the population length")
        self._initial_behaviour_reduced = reduced.copy()
        self._initially_vaccinated = initially_vaccinated.copy()

        self.agents = [
            Agent(i, int(self.degrees[i]),
                  float(self.lambda_plus[i] * (self.parameters.get("brf", 1.0) if reduced[i] else 1.0)),
                  float(self.lambda_minus[i]),
                  "RV" if initially_vaccinated[i] else ("SBR" if reduced[i] else "S"),
                  behaviour_reduced=bool(reduced[i]),
                  ever_immunized=bool(initially_vaccinated[i]))
            for i in range(len(self.degrees))
        ]
        self.total_degree = int(np.sum(self.degrees))
        initial_susceptibility = np.asarray(
            [self._susceptibility(agent) for agent in self.agents],
            dtype=float,
        )
        self._susceptibility_sampler = _FenwickSampler(initial_susceptibility)
        self._import_target_sampler = _FenwickSampler(self.degrees * initial_susceptibility)
        self._infection_pressure = np.zeros(len(self.agents), dtype=float)
        self._target_sampler = _FenwickSampler(np.zeros(len(self.agents)))
        self._infectious_sampler = _FenwickSampler(np.zeros(len(self.agents)))
        self._infectious_agent_ids = []
        self._infectious_agent_positions = np.full(len(self.agents), -1, dtype=int)
        self._behaviour_sampler = _FenwickSampler(
            self._initial_behaviour_reduced & ~self._initially_vaccinated
        )
        self.baseline_lambda_plus = self.lambda_plus.copy()
        self._lambda_plus_current = np.asarray(
            [agent.lambda_plus for agent in self.agents],
            dtype=float,
        )
        self.n = len(self.agents)
        self.vacc1_t = np.asarray(vacc1_t if vacc1_t is not None else [], dtype=int).copy()
        self.vacc2_t = np.asarray(vacc2_t if vacc2_t is not None else [], dtype=int).copy()
        self._vacc1_schedule = self.vacc1_t.copy()
        self._vacc2_schedule = self.vacc2_t.copy()
        if np.any(self.vacc1_t < 0) or np.any(self.vacc2_t < 0):
            raise ValueError("vaccination schedules must contain non-negative counts")

        ts = np.arange(52 * 4)
        self.ecdf1 = self._waning_ecdf(ts, "x01", "f1")
        self.ecdf2 = self._waning_ecdf(ts, "x02", "f2")
        self.ecdf_inf = self._waning_ecdf(ts, "x0inf", "f2")

        self.t = 0.0
        self.time_queue = []
        self._queue_counter = itertools.count()
        self._edge_last_rejection_times = {}
        self.result_df = []
        self.record_events = bool(record_events)
        self.event_count = 0
        self.diagnosis_times = []
        self.infection_id = 1
        self.vaccination_id = -1
        self.successful_finished = True
        self.max_number_updates = 10**7
        self.import_check = False
        self.import_start = 0
        self.imports = 0
        self.initialized = False
        self.diagnosed_count = 0
        self.total_immunized = int(np.count_nonzero(initially_vaccinated))
        self.I_degree_list = []
        self.diag = None
        self._base_diag = None
        self.time_dependent_diagnosis = bool(self.parameters.get("time_dependent_diagnosis", False))

    def reset(self, parameters=None, rng=None, record_events=None):
        """Reset a completed run to its initial population for another sample."""
        if parameters is not None:
            self.parameters = dict(parameters)
        if rng is not None:
            self.rng = rng
        if record_events is not None:
            self.record_events = bool(record_events)

        brf = float(self.parameters.get("brf", 1.0))
        for agent in self.agents:
            index = agent.id
            reduced = bool(self._initial_behaviour_reduced[index])
            vaccinated = bool(self._initially_vaccinated[index])
            agent.lambda_plus = self.lambda_plus[index] * (brf if reduced else 1.0)
            agent.lambda_minus = self.lambda_minus[index]
            agent.status = "RV" if vaccinated else ("SBR" if reduced else "S")
            agent.infection_id = 0
            agent.infection_round = 0
            agent.infectiousness = 0.0
            agent.behaviour_reduced = reduced
            agent.ever_immunized = vaccinated
            agent.infection_time = 0.0
            agent.infection_source = -1

        self.baseline_lambda_plus = self.lambda_plus.copy()
        self._lambda_plus_current[:] = [agent.lambda_plus for agent in self.agents]
        self.vacc1_t = self._vacc1_schedule.copy()
        self.vacc2_t = self._vacc2_schedule.copy()
        susceptibility = np.asarray(
            [self._susceptibility(agent) for agent in self.agents], dtype=float
        )
        self._susceptibility_sampler.replace_all(susceptibility)
        self._import_target_sampler.replace_all(self.degrees * susceptibility)
        self._infection_pressure.fill(0.0)
        self._target_sampler.clear()
        self._infectious_sampler.clear()
        self._infectious_agent_ids = []
        self._infectious_agent_positions.fill(-1)
        self._behaviour_sampler.replace_all(
            self._initial_behaviour_reduced & ~self._initially_vaccinated
        )
        waning_times = np.arange(52 * 4)
        self.ecdf1 = self._waning_ecdf(waning_times, "x01", "f1")
        self.ecdf2 = self._waning_ecdf(waning_times, "x02", "f2")
        self.ecdf_inf = self._waning_ecdf(waning_times, "x0inf", "f2")

        self.t = 0.0
        self.time_queue = []
        self._queue_counter = itertools.count()
        self._edge_last_rejection_times = {}
        self.result_df = []
        self.event_count = 0
        self.diagnosis_times = []
        self.infection_id = 1
        self.vaccination_id = -1
        self.successful_finished = True
        self.import_check = False
        self.import_start = 0
        self.imports = 0
        self.initialized = False
        self.diagnosed_count = 0
        self.total_immunized = int(np.count_nonzero(self._initially_vaccinated))
        self.I_degree_list = []
        self.diag = None
        self._base_diag = None
        self.time_dependent_diagnosis = bool(self.parameters.get("time_dependent_diagnosis", False))

    def _waning_ecdf(self, times, x_key, f_key):
        p = self.parameters
        x0 = float(p.get(x_key, 0.0))
        f = float(p.get(f_key, 1.0))
        delta_s = float(p.get("delta_s", 0.0))
        delta_l = float(p.get("delta_l", 0.0))
        ic50 = float(p.get("ic50", 1.0))
        concentration = x0 * f * np.exp(-delta_s * times) + x0 * (1.0 - f) * np.exp(-delta_l * times)
        efficacy = concentration / (concentration + ic50) if ic50 > 0 else np.ones_like(concentration)
        return 1.0 - efficacy

    def _push(self, time, event_id, agent_id=None, infection_id=0):
        heapq.heappush(
            self.time_queue,
            (float(time), next(self._queue_counter), int(event_id), agent_id, int(infection_id)),
        )

    def _record_event(self, event_id, agent_id, infection_id):
        self.event_count += 1
        if event_id in (8, 12):
            self.diagnosis_times.append(self.t)
        if self.record_events:
            degree = self.agents[agent_id].degree if agent_id is not None and agent_id >= 0 else None
            self.result_df.append([self.t, event_id, degree, infection_id])

    def initialize_reaction_dict(self, diag):
        """Compatibility entry point with the mean-field simulator."""
        self.diag = float(diag)

    def initialize(self, diag=None):
        """Initialize seeds and pre-schedule vaccination events."""
        if self.initialized:
            return
        if diag is not None:
            self.diag = float(diag)
        if self.diag is None or self.diag < 0:
            raise ValueError("a non-negative diagnosis rate must be provided")

        i0 = int(self.parameters.get("I0", 0))
        eligible = np.flatnonzero(self.degrees > 10)
        if i0 < 0 or i0 > len(eligible):
            raise ValueError("I0 must not exceed the number of agents with positive degree")
        seeds = self.rng.choice(eligible, size=i0, replace=False) if i0 else []
        exposed_count = (i0 + 1) // 2
        for order, agent_id in enumerate(seeds):
            agent = self.agents[int(agent_id)]
            inf_id = self.infection_id
            self.infection_id += 1
            agent.infection_id = inf_id
            agent.infection_round = 1
            self._record_event(1, agent.id, inf_id)
            if order < exposed_count:
                self._set_status(agent, "E1")
                self._push(self.t + self._erlang(3, self._scale_e), 6, agent.id, inf_id)
            else:
                agent.infectiousness = 1.0
                self._set_status(agent, "I1")
                agent.infection_time = self.warm_up
                self._record_event(6, agent.id, inf_id)
                self.I_degree_list.append(agent.degree)
                self._schedule_illness(agent, inf_id, 1)

        for agent in self.agents:
            if agent.status == "RV":
                self._push(self.t + self._waning_time(self.ecdf2), 17, agent.id, 0)
        self._schedule_initial_vaccinations()
        self.initialized = True

    @property
    def _scale_e(self):
        return float(self.parameters.get("scale_E", 1.0))

    @property
    def _scale_i(self):
        return float(self.parameters.get("scale_I", 0.4))

    def _erlang(self, shape, scale):
        if scale <= 0:
            return 0.0
        return float(self.rng.gamma(shape, scale))

    def _schedule_initial_vaccinations(self):
        eligible = [a.id for a in self.agents if a.status in ("S", "SBR")]
        for week, count in enumerate(self.vacc1_t):
            for _ in range(int(count)):
                if not eligible:
                    return
                position = int(self.rng.integers(len(eligible)))
                agent_id = eligible[position]
                eligible[position] = eligible[-1]
                eligible.pop()
                self._push(week + float(self.rng.random()), 14 if self.agents[agent_id].status == "SBR" else 13,
                           agent_id, self.vaccination_id)
                self.vaccination_id -= 1

    def initialize_imports(self, imports_t):
        """Schedule imported infection counts by week."""
        for week, count in enumerate(imports_t):
            for _ in range(int(count)):
                self._push(self.t + week + float(self.rng.random()) * 0.05, 18)

    def _susceptibility(self, agent):
        p = self.parameters
        if agent.status == "S":
            return 1.0
        if agent.status == "SBR":
            return 1.0
        if agent.status == "S2I":
            return max(0.0, 1.0 - float(p.get("ve_I", 0.0)))
        if agent.status == "S2V":
            return max(0.0, 1.0 - float(p.get("ve", 0.0)))
        return 0.0

    def _target_weight(self, agent):
        return self._susceptibility(agent) * self._infection_pressure[agent.id]

    def _infectious_weight(self, agent):
        if agent.status == "I1" and agent.infectiousness > 0:
            return agent.infectiousness
        if agent.status == "I2" and agent.infectiousness > 0:
            return agent.infectiousness * float(self.parameters.get("infectiousness_2nd_factor", 1.0))
        return 0.0

    def _set_status(self, agent, status):
        old_infectiousness = self._infectious_sampler.values[agent.id]
        agent.status = status
        susceptibility = self._susceptibility(agent)
        self._susceptibility_sampler.set(agent.id, susceptibility)
        self._import_target_sampler.set(agent.id, agent.degree * susceptibility)

        new_infectiousness = self._infectious_weight(agent)
        delta_infectiousness = new_infectiousness - old_infectiousness
        if delta_infectiousness:
            plus = agent.lambda_plus
            minus = agent.lambda_minus
            formation = self._lambda_plus_current * plus
            dissolution = self.lambda_minus * minus
            denominator = formation + dissolution
            pair_probability = np.divide(
                formation,
                denominator,
                out=np.zeros_like(formation),
                where=denominator > 0,
            )
            self._infection_pressure += delta_infectiousness * pair_probability
            np.maximum(self._infection_pressure, 0.0, out=self._infection_pressure)
            self._infectious_sampler.set(agent.id, new_infectiousness)
            if old_infectiousness == 0 and new_infectiousness > 0:
                self._infectious_agent_positions[agent.id] = len(self._infectious_agent_ids)
                self._infectious_agent_ids.append(agent.id)
            elif old_infectiousness > 0 and new_infectiousness == 0:
                position = self._infectious_agent_positions[agent.id]
                last_id = self._infectious_agent_ids.pop()
                if position < len(self._infectious_agent_ids):
                    self._infectious_agent_ids[position] = last_id
                    self._infectious_agent_positions[last_id] = position
                self._infectious_agent_positions[agent.id] = -1
            self._target_sampler.replace_all(
                self._susceptibility_sampler.values * self._infection_pressure
            )
        else:
            self._target_sampler.set(agent.id, self._target_weight(agent))
        self._behaviour_sampler.set(agent.id, float(status == "SBR"))

    def _sample_target(self):
        if self._target_sampler.total <= 0:
            return None
        return self.agents[self._target_sampler.sample(float(self.rng.random()))]

    def _sample_infectious_for(self, target):
        if not self._infectious_agent_ids:
            return None
        infectious_ids = np.asarray(self._infectious_agent_ids, dtype=int)
        plus_product = self._lambda_plus_current[infectious_ids] * target.lambda_plus
        minus_product = self.lambda_minus[infectious_ids] * target.lambda_minus
        denominator = plus_product + minus_product
        pair_probabilities = np.divide(
            plus_product,
            denominator,
            out=np.zeros_like(plus_product),
            where=denominator > 0,
        )
        weights = self._infectious_sampler.values[infectious_ids] * pair_probabilities
        total = float(np.sum(weights))
        if total <= 0:
            return None
        np.cumsum(weights, out=weights)
        index = int(np.searchsorted(weights, float(self.rng.random()) * total, side="right"))
        index = min(index, len(infectious_ids) - 1)
        return (
            self.agents[int(infectious_ids[index])],
            float(denominator[index]),
            float(pair_probabilities[index]),
        )

    def _edge_rates(self, i, j):
        first, second = self.agents[i], self.agents[j]
        formation = first.lambda_plus * second.lambda_plus
        dissolution = first.lambda_minus * second.lambda_minus
        return formation, dissolution

    @staticmethod
    def _stationary_edge_probability(formation, dissolution):
        denominator = formation + dissolution
        return formation / denominator if denominator > 0 else 0.0

    def _edge_acceptance_probability(self, target, source, time, delta_tx, rate=None):
        if rate is None:
            formation, dissolution = self._edge_rates(target.id, source.id)
            rate = formation + dissolution
        if rate <= 0:
            return 0.0
        pair = (min(target.id, source.id), max(target.id, source.id))
        delta_t = max(0.0, time - self._edge_last_rejection_times.get(
            pair, self.warm_up
        ))
        if time - source.infection_time < delta_tx:
            delta_tx = delta_t
        return -np.expm1(-rate * min(delta_t, delta_tx))

    def _edge_exists(self, target, source, time, rate=None, stationary_probability=None):
        pair = (min(target.id, source.id), max(target.id, source.id))
        if rate is None or stationary_probability is None:
            formation, dissolution = self._edge_rates(target.id, source.id)
            rate = formation + dissolution
            stationary_probability = formation / rate if rate > 0 else 0.0
        if rate <= 0:
            return False

        rejection_rate = self._susceptibility(target) * (1.0 - stationary_probability)
        delta_tx = (
            float(self.rng.exponential(1.0 / rejection_rate))
            if rejection_rate > 0 else np.inf
        )
        edge_probability = self._edge_acceptance_probability(
            target, source, time, delta_tx, rate
        )
        if float(self.rng.random()) < edge_probability:
            return True
        self._edge_last_rejection_times[pair] = float(time)
        return False

    def _set_lambda_plus(self, agent, value):
        old_lambda_plus = agent.lambda_plus
        old_formation = self._lambda_plus_current * old_lambda_plus
        dissolution = self.lambda_minus * agent.lambda_minus
        old_denominator = old_formation + dissolution
        old_probability = np.divide(
            old_formation,
            old_denominator,
            out=np.zeros_like(old_formation),
            where=old_denominator > 0,
        )

        agent.lambda_plus = float(value)
        self._lambda_plus_current[agent.id] = agent.lambda_plus
        infectiousness = self._infectious_sampler.values[agent.id]
        new_formation = self._lambda_plus_current * agent.lambda_plus
        new_denominator = new_formation + dissolution
        new_probability = np.divide(
            new_formation,
            new_denominator,
            out=np.zeros_like(new_formation),
            where=new_denominator > 0,
        )
        if infectiousness > 0:
            self._infection_pressure += infectiousness * (new_probability - old_probability)
            np.maximum(self._infection_pressure, 0.0, out=self._infection_pressure)

        infectious_ids = np.asarray(self._infectious_agent_ids, dtype=int)
        if len(infectious_ids):
            formation = self._lambda_plus_current[infectious_ids] * agent.lambda_plus
            dissolution = self.lambda_minus[infectious_ids] * agent.lambda_minus
            denominator = formation + dissolution
            pair_probabilities = np.divide(
                formation,
                denominator,
                out=np.zeros_like(formation),
                where=denominator > 0,
            )
            self._infection_pressure[agent.id] = float(
                np.dot(self._infectious_sampler.values[infectious_ids], pair_probabilities)
            )
        else:
            self._infection_pressure[agent.id] = 0.0
        self._target_sampler.set(agent.id, self._target_weight(agent))

    def _schedule_illness(self, agent, inf_id, disease_round):
        scale = self._scale_i / (float(self.parameters.get("dpsi", 1.0)) if disease_round == 2 else 1.0)
        recovery_delay = self._erlang(5, scale)
        if float(self.parameters.get("long_mpox_prob", 0.0)) > 0 and self.rng.random() < float(self.parameters["long_mpox_prob"]):
            recovery_delay = 28.0 + 152.0 * float(self.rng.random())
        recovery_event = 7 if disease_round == 1 else 11
        diagnosis_event = 8 if disease_round == 1 else 12
        diag = self.diag
        diagnosis_delay = float(self.rng.exponential(1.0 / diag)) if diag and diag > 0 else np.inf
        if diagnosis_delay < recovery_delay:
            self._push(self.t + diagnosis_delay, diagnosis_event, agent.id, inf_id)
            self._push(self.t + recovery_delay, 9, agent.id, inf_id)
        else:
            self._push(self.t + recovery_delay, recovery_event, agent.id, inf_id)

    def _update_diagnosis_rate(self):
        if self.time_dependent_diagnosis:
            self.diag = 1.0 / (
                max(log10(self.diagnosed_count + 1e-6), 1.0)
                * max(self._base_diag, 1e-12)
            )

    def _new_infection(self, target, source, imported=False):
        previous_status = target.status
        second = previous_status in ("S2I", "S2V")
        infection_event = 4 if previous_status == "S2V" else (3 if second else (2 if previous_status == "SBR" else 1))
        target.infectiousness = 0.0
        self._set_status(target, "E2" if second else "E1")
        target.infection_round = 2 if second else 1
        target.infection_id = self.infection_id
        inf_id = self.infection_id
        self.infection_id += 1
        event_id = infection_event + 100 if imported else infection_event
        self._record_event(event_id, target.id, inf_id)
        self._push(self.t + self._erlang(3, self._scale_e), 10 if second else 6, target.id, inf_id)
        if source is not None:
            target.infection_source = source.id
        return inf_id

    def _infection_attempt(self):
        target = self._sample_target()
        sampled_source = self._sample_infectious_for(target) if target is not None else None
        if target is None or sampled_source is None:
            return
        source, rate, stationary_probability = sampled_source
        if target.id == source.id:
            return
        if self._edge_exists(
            target, source, self.t, rate, stationary_probability
        ):
            self._new_infection(target, source)

    def _import_infection(self, target=None):
        if self.imports <= 0:
            return
        if target is None:
            if self._import_target_sampler.total <= 0:
                return
            target = self.agents[
                self._import_target_sampler.sample(float(self.rng.random()))
            ]
        if target is None:
            return
        self.imports -= 1
        second = target.status in ("S2I", "S2V")
        event = (104 if target.status == "S2V" else 103) if second else (102 if target.status == "SBR" else 101)
        target.infection_round = 2 if second else 1
        target.infectiousness = 1.0
        self._set_status(target, "I2" if second else "I1")
        target.infection_time = self.t
        target.infection_id = self.infection_id
        inf_id = self.infection_id
        self.infection_id += 1
        self._record_event(event, target.id, inf_id)
        self.I_degree_list.append(target.degree)
        recovery_delay = self._erlang(5, self._scale_i / (
            float(self.parameters.get("dpsi", 1.0)) if second else 1.0
        ))
        if recovery_delay > 0:
            diagnosis_delay = float(self.rng.random()) * recovery_delay
        else:
            diagnosis_delay = 0.0
        diagnosis_event = 12 if second else 8
        self._push(self.t + diagnosis_delay, diagnosis_event, target.id, inf_id)
        self._push(self.t + recovery_delay, 9, target.id, inf_id)

    def _waning_time(self, ecdf):
        return float(np.searchsorted(ecdf, self.rng.random(), side="right"))

    def _process_queue_event(self, event_id, agent_id, inf_id):
        if event_id == 18:
            self.imports += 1
            self._record_event(event_id, -1, 0)
            return
        if agent_id is None or agent_id < 0 or agent_id >= self.n:
            return
        agent = self.agents[agent_id]
        if event_id in (13, 14, 15):
            expected_status = "RV" if event_id == 15 else ("SBR" if event_id == 14 else "S")
            if agent.status != expected_status:
                self._record_event(event_id + 100, agent.id, inf_id)
                return
            self._set_status(agent, "RV")
            agent.behaviour_reduced = False
            self._set_lambda_plus(agent, self.baseline_lambda_plus[agent.id])
            if not agent.ever_immunized:
                agent.ever_immunized = True
                self.total_immunized += 1
            if event_id in (13, 14):
                first = True
                start = int(np.floor(self.t)) + 2
                end = min(start + 2, len(self.vacc2_t) - 1)
                for week in range(start, end + 1):
                    if self.vacc2_t[week] > 0:
                        self.vacc2_t[week] -= 1
                        self._push(week + float(self.rng.random()), 15, agent.id, inf_id)
                        first = False
                        break
                if first:
                    self._push(self.t + self._waning_time(self.ecdf1), 17, agent.id, inf_id)
            else:
                self._push(self.t + self._waning_time(self.ecdf2), 17, agent.id, inf_id)
            self._record_event(event_id, agent.id, inf_id)
            return
        if event_id == 5:
            if agent.status == "SBR":
                self._set_status(agent, "S")
                agent.behaviour_reduced = False
                self._set_lambda_plus(agent, self.baseline_lambda_plus[agent.id])
            self._record_event(event_id, agent.id, inf_id)
            return
        if event_id == 6 and agent.status == "E1" and agent.infection_id == inf_id:
            agent.infectiousness = 1.0
            self._set_status(agent, "I1")
            agent.infection_time = self.t
            self.I_degree_list.append(agent.degree)
            self._schedule_illness(agent, inf_id, 1)
        elif event_id == 10 and agent.status == "E2" and agent.infection_id == inf_id:
            agent.infectiousness = 1.0
            self._set_status(agent, "I2")
            agent.infection_time = self.t
            self.I_degree_list.append(agent.degree)
            self._schedule_illness(agent, inf_id, 2)
        elif event_id in (8, 12) and agent.status in ("I1", "I2") and agent.infection_id == inf_id:
            agent.infectiousness = 0.0
            self._set_status(agent, "D")
            self.diagnosed_count += 1
            self._update_diagnosis_rate()
            self._set_lambda_plus(agent, 0.0)
        elif event_id in (7, 9, 11) and agent.status in ("I1", "I2", "D") and agent.infection_id == inf_id:
            was_diagnosed = agent.status == "D"
            agent.infectiousness = 0.0
            self._set_status(agent, "RI")
            if was_diagnosed or agent.behaviour_reduced:
                self._set_lambda_plus(agent, self.baseline_lambda_plus[agent.id])
                agent.behaviour_reduced = False
            if not agent.ever_immunized:
                agent.ever_immunized = True
                self.total_immunized += 1
            self._push(self.t + self._waning_time(self.ecdf_inf), 16, agent.id, inf_id)
        elif event_id == 16 and agent.status == "RI" and agent.infection_id == inf_id:
            self._set_status(agent, "S2I")
        elif event_id == 17 and agent.status == "RV":
            self._set_status(agent, "S2V")
        else:
            return
        self._record_event(event_id, agent.id, inf_id)

    def _infection_rate(self, beta):
        return max(0.0, float(beta)) * self._target_sampler.total

    def simulate(self, beta, diag, T):
        """Run through absolute time ``T`` and return the event-record list."""
        if T < self.t:
            raise ValueError("T must be greater than or equal to the current simulation time")
        if self.diag is None:
            self.initialize_reaction_dict(diag)
        else:
            self.diag = float(diag)
        self._base_diag = float(diag)
        self._update_diagnosis_rate()
        self.initialize()
        beta = float(beta)
        while self.t < T:
            if self.event_count >= self.max_number_updates:
                self.successful_finished = False
                break

            infection_rate = self._infection_rate(beta)
            import_rate = (
                max(0.0, beta) * self.imports
                * self._import_target_sampler.total / self.total_degree
                if self.total_degree > 0 else 0.0
            )
            return_rate = (
                float(self.parameters.get("return_rate", 0.0)) * self._behaviour_sampler.total
                if self.t >= 10 else 0.0
            )
            total_rate = infection_rate + import_rate + return_rate
            ssa_time = self.t + float(self.rng.exponential(1.0 / total_rate)) if total_rate > 0 else np.inf
            queue_time = self.time_queue[0][0] if self.time_queue else np.inf
            if min(ssa_time, queue_time) >= T:
                self.t = float(T)
                break

            if ssa_time < queue_time:
                self.t = ssa_time
                event_draw = self.rng.random() * total_rate
                if event_draw < infection_rate:
                    self._infection_attempt()
                elif event_draw < infection_rate + import_rate:
                    if self._import_target_sampler.total > 0:
                        target = self.agents[
                            self._import_target_sampler.sample(float(self.rng.random()))
                        ]
                        self._import_infection(target)
                elif return_rate > 0:
                    agent = self.agents[self._behaviour_sampler.sample(float(self.rng.random()))]
                    self._process_queue_event(5, agent.id, 0)
            else:
                self.t, _, event_id, agent_id, inf_id = heapq.heappop(self.time_queue)
                self._process_queue_event(event_id, agent_id, inf_id)

            if self.import_check and (
                self.infection_id - self.import_start > 50
                or not any(a.status in ("E1", "I1", "E2", "I2") for a in self.agents)
            ):
                break
        return self.result_df

    def agent_dataframe(self):
        """Return per-agent final status and event-history fields as a NumPy array."""
        return np.asarray(
            [
                (a.id, a.degree, a.status, a.infection_id, a.infection_round,
                 a.lambda_plus, a.lambda_minus, a.behaviour_reduced, a.ever_immunized)
                for a in self.agents
            ],
            dtype=object,
        )


# Alias reflecting the original mean-field class name and the combined design.
Mpox_endemic_HAS_model = HASMeanFieldSimulator
