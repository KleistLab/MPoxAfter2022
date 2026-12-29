# HAS / mean-field agent-based simulator

This implementation combines the event and immunity logic in
`codes/stochastic_model/full_model.py` with the dynamic edge sampling approach
in `codes/HAS_final`. It is pure Python; the existing Cython sources are not
modified.

## Basic use

```python
import numpy as np
from codes.HAS_mean_field_simulator import HASMeanFieldSimulator

parameters = {
    "I0": 2,
    "scale_E": 1.0,
    "scale_I": 0.4,
    "dpsi": 1.0,
    "ve": 0.0,
    "ve_I": 0.0,
    "brf": 0.03,
    "return_rate": 0.03,
    "long_mpox_prob": 0.0,
    "x01": 80, "x02": 673, "x0inf": 1500,
    "f1": 0.89, "f2": 0.94,
    "delta_s": 0.23, "delta_l": 0.0028,
    "ic50": 23.98,
}

sim = HASMeanFieldSimulator(
    degrees=np.array([8, 12, 4]),
    lambda_plus=np.array([0.3, 0.4, 0.2]),
    lambda_minus=np.array([0.2, 0.2, 0.2]),
    parameters=parameters,
    behaviour_reduced=np.array([False, True, False]),
    vacc1_t=np.zeros(30, dtype=int),
    vacc2_t=np.zeros(30, dtype=int),
    rng=np.random.default_rng(42),
)
sim.initialize_reaction_dict(diag=0.1)
result_df = sim.simulate(beta=0.2, diag=0.1, T=25)
```

`degrees`, `lambda_plus`, and `lambda_minus` must have one value per agent.
The optional behavior and vaccination flags are also per-agent arrays.
Vaccination schedules are counts by week. `result_df` contains
`[time, event, degree, infection_id]`, matching the original mean-field output
shape. For import-stimulation events (event 18), degree is `None` because the
event does not refer to an agent. `agent_dataframe()` returns per-agent rows
including agent IDs, statuses, and edge-rate values.
The ABC-SMC loader does not treat the HAS population column
`MPX_VACC_STATUS_1` as prior vaccination: in HAS it indicates vaccination
eligibility, while agents begin unvaccinated and receive doses from the
weekly vaccination schedule.

## HAS infection pressure and edge check

For susceptible agent `i` and infectious agent `j`, the HAS stationary edge
probability is
`c1_ij = lambda_plus_i*lambda_plus_j /
(lambda_plus_i*lambda_plus_j + lambda_minus_i*lambda_minus_j)`.
The infection propensity is `beta * sum_i(s_i * sum_j(q_j*c1_ij))`, where
`s_i` is the target's susceptibility and `q_j` its infectiousness. This is
updated by vectorized source contributions and sampled with a Fenwick tree;
infection partners are sampled conditionally using `q_j*c1_ij`.

The edge-existence check follows HAS's leaped rejection procedure rather than
sampling an independent stationary edge. For pair rates
`a=lambda_plus_i*lambda_plus_j`, `b=lambda_minus_i*lambda_minus_j`, last
rejection time `t0`, current time `t`, and a sampled
`delta_tx ~ Exponential(1/(s_i*(1-c1_ij)))`, HAS uses:
`p_edge = 1 - exp(-(a+b)*min(t-t0, delta_tx))`.
If `t - infection_time_j < delta_tx`, it substitutes `delta_tx=t-t0`.
A failed edge check records the rejection time, as in `HAS_final`.

The priority queue carries incubation completion, diagnosis, recovery,
vaccination, immunity waning, and import events. As in the mean-field model,
an import event increases an import-force counter; it does not immediately
infect an agent. The next infection proposal attributable to that force
consumes one counter unit, selects a susceptible agent in proportion to
degree and susceptibility, and makes that agent infectious immediately.
Imported infections receive event IDs 101–104 and have a diagnosis delay
sampled uniformly between infection and recovery. Recovery waning returns
agents to the reinfection-susceptible state (`S2I`); vaccine waning returns
them to `S2V`.

## ABC-SMC fitting

`abc_smc.py` uses the parameter-set names and sample CSV columns (`beta`,
`diag`, `seed`) from `codes/stochastic_model/abc_smc.py`. It expects population
and case files under `data/`, and sample files at
`inputs/<model>/<run>.csv`; paths can be overridden with `--population`,
`--cases`, `--input`, and `--output`.

```bash
python3 codes/HAS_mean_field_simulator/abc_smc.py 0 100 model1 calibration
```

By default, it writes weekly and cumulative diagnosis distances to
`results/<model>/<run>/result_<start>_<end>.csv`. Add `--final_run` to write
each simulation's event log instead.
Add `--workers 4` (or another count suited to available CPU and memory) to run
independent samples in parallel. Each worker holds a copy of the population
arrays and its own simulation state. For distance-only fitting, complete event
logs are not retained; diagnosis times and event limits are still tracked.
Fenwick sampler buffers are reused across worker resets, and selected-pair
rates are carried into the HAS edge check to avoid redundant calculations.
