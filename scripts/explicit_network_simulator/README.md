# Explicit temporal-network outbreak simulator

For the full model specification—including network-rate equations, state
transitions, vaccine allocation, imports, event codes, defaults, and known
assumptions—see [`MODEL.md`](MODEL.md).

This simulator replaces the mean-field force of infection with an explicit,
undirected contact graph. It is implemented in C++17 and uses an exact
event-driven simulation of the specified stochastic process.

## Model

For each unordered pair of people `(i, j)`, contacts are an independent
continuous-time two-state process:

- an absent edge forms at rate `lambda_plus[i] * lambda_plus[j]`;
- a present edge dissolves at rate `lambda_minus[i] * lambda_minus[j]`.

The stationary edge probability is therefore
`a / (a + b)`, where `a` and `b` are those pair-specific rates. The graph is
created on the fly, starting empty and evolving for `network_warmup` time units
before the outbreak starts. The actual degree fluctuates; `mu_1` (or
`SEX_PARTNERS_MALE_ANAL_UNCODED / 12` when `mu_1` is absent) supplies
import-sampling weights and degree output, while the raw
`SEX_PARTNERS_MALE_ANAL_UNCODED` values determine seed eligibility.
The `lambda_plus`/`lambda_minus` columns determine contact dynamics. Check the
simulated mean degree in `trajectory.csv` against the intended contact level.

Infections occur at rate `beta` per active infectious-susceptible edge, scaled
by the target's susceptibility and (for breakthrough infections) the configured
infectiousness multiplier. `gamma` is a recovery-rate parameter in inverse
time units. Infectious duration is Erlang-5 with mean `1/gamma`; incubation is
Erlang-1 (exponential) with mean `scale_E`, one week under the supplied
`scale_E=1` setting. Recovery, diagnosis, immunity waning,
vaccination, imports, and behaviour return are scheduled individual events.
The existing antibody-decay/IC50 equations define the non-Markovian waning
times. Time is measured in weeks by default.

The network's independent edge processes and epidemic transitions are sampled
exactly for this model. Network warm-up from the empty state is finite, so it
approximates rather than guarantees a stationary initial graph. This is a
deliberate explicit initial condition, and its duration can be adjusted.

The model retains the HAS event conventions: the initial infections are seeded
uniformly among agents whose raw `SEX_PARTNERS_MALE_ANAL_UNCODED` degree is
greater than 5 (strictly), with the configured `I0` count; initial reduced
behaviour is scaled by `brf`; initial reductions can return after week 10 at
`return_rate`; diagnosis stops transmission, immediately dissolves the
diagnosed agent's current edges, and suppresses new contact formation until
recovery; vaccination and import schedules are applied by week. Imports enter
the force-of-infection process as in `HASMeanFieldSimulator`.

## Build

From the repository root:

```bash
python3 -m pip install -r codes/scripts/explicit_network_simulator/requirements-build.txt
cd codes/scripts/explicit_network_simulator
python3 setup.py build_ext --inplace
cd ../../..
```

The build requires a C++17 compiler. Runtime Python dependencies are NumPy and
pandas, already used elsewhere in this project.

## Inputs and run conventions

The default population input is `codes/data/mpox_2022_paper/population2.csv`;
it contains the active agents and the HAS edge-rate columns. The codebase's
`population.csv` is the larger population including zero-degree agents and
does not contain those rates. The active population rows correspond to the
nonzero-degree rows in that file, and the union of the two behavior flags is
the initial reduced-behavior flag used by this simulator.

The population CSV follows the HAS input convention and must contain:

- `SEX_PARTNERS_MALE_ANAL_UNCODED`
- `lambda_plus`
- `lambda_minus`

`mu_1` supplies the per-person expected-degree value; otherwise the degree
output/import weight is `SEX_PARTNERS_MALE_ANAL_UNCODED / 12`. With the supplied
population2 rates, `mu_1` is calibrated to approximately
`lambda_plus[i] * sum(lambda_plus)`, so the stationary edge process reproduces
the target expected degree closely. Realized degrees still fluctuate.
Behavior reduction is read from `MPX_VERHALTEN_REDUCED`, or from the union of the
strongly/somewhat reduced flags. `MPX_VACC_STATUS_1` is not treated as previous
vaccination, matching the existing simulator.

The case CSV uses `start_date_week`, `reported_cases`, `first_dosis`, and
`second_dosis`; `imports_reported` is used when the selected model enables
imports. Calibration sample CSVs use `beta`, `diag`, and `seed`. The ABC
calibration path fixes recovery gamma from `scale_I` and rejects a `gamma`
column; `diag` is the diagnosis hazard in inverse weeks. The general-purpose
runner still supports explicit `gamma` samples for non-calibration runs.
Weekly vaccine counts are multiplied by `1 - share0`, matching the existing
mean-field model's adjustment from the full-population timeline to the active
population.

Run candidate parameter samples (same range/index pattern as the existing
scripts):

```bash
python3 -m codes.scripts.explicit_network_simulator.runner 0 100 model1 calibration
```

Add `--final_run` to save each run's `result_<index>.csv` (all
disease/intervention events, in the original-model-style columns),
`events_<index>.csv` (the same events with agent/source details), transmission
tree, and weekly trajectory. Network events remain separate in
`network_events_<index>.csv` when `--record-network-events` is supplied.
`--workers N` runs independent parameter samples concurrently.
Progress is printed as each sample finishes, including the completed/total
count and (for distance runs) its distances.
Population, case, sample, and output paths can be overridden with
`--population`, `--cases`, `--input`, and `--output`.
Network logs (when requested) use event `1` for edge formation and `-1` for
edge removal. They include the warm-up interval from `-network_warmup` onward,
so replaying from an empty graph at that time reconstructs the active edges.

Run ABC-style distances for a CSV containing `beta`, `diag`, and `seed`.
Recovery gamma is fixed as `1 / (5 * scale_I)`:

```bash
python3 -m codes.scripts.explicit_network_simulator.abc_smc \
  0 100 model1 calibration --workers 4
```

By default this compares cases through `2022-10-31`; override the cutoff with
`--case-cutoff YYYY-MM-DD`. The output CSV contains the weekly Euclidean
distance and the Euclidean distance between cumulative case trajectories.
`--input` and `--output` use the same path conventions as `runner`.

Evaluate the same fitted `beta`/`diag`/`seed` rows across the full observed
timeline, applying optional hypothesis columns only after 2022-10-31:

```bash
python3 -m codes.scripts.explicit_network_simulator.abc_smc_full_timeline \
  0 100 model1 calibration --workers 4
```

By default, the full-timeline command takes the observation end date from the
case file and changes parameters after the 2022-10-31 training period. It
does not enable detailed event logging; it writes the distance results for
the selected sample range. Its alternative-model hypothesis columns are:

| Model/hypothesis | Sample column | Effect after the cutoff |
|---|---|---|
| `model_dpsi`: reinfection duration | `dpsi` | Scales Erlang-5 duration for later second-or-later infections, including vaccine-breakthrough infections; already-sampled durations are unchanged. |
| `model_2ndinf`: reinfection infectiousness | `infectiousness_2nd_factor` | Sets relative infectiousness for second-or-later infections and updates active second infections at the cutoff. |
| `model_2nddiag`: reinfection diagnosis | `diag_2nd_factor` | Multiplies the diagnosis hazard for second-or-later infections; first-infection diagnosis is unaffected by this factor. |
| `model_diag`: general diagnosis rescaling | `diag_factor` or `diag2` | `diag_factor` multiplies the general diagnosis hazard after the cutoff; `diag2`, if supplied, is the absolute post-cutoff hazard and takes precedence. |
| `model_long`: long spreader probability | `long_mpox_prob` | Per newly scheduled infection, the probability of replacing Erlang duration with a uniform 28–180 day duration, including imported infections. |

These columns are optional; absent columns retain the selected model's
post-cutoff settings. The command also accepts `beta2` and `seed2`; `beta2`
sets post-cutoff transmission, while `seed2` optionally reseeds the
post-cutoff simulation. The output distances cover the entire selected case
timeline.

For example, evaluate the `dpsi` hypothesis using the selected rows in its
final-run sample file:

```bash
python3 -m codes.scripts.explicit_network_simulator.abc_smc_full_timeline \
  0 100 model_dpsi final_run \
  --input codes/inputs/model_dpsi/final_run.csv \
  --output codes/results/explicit_network/model_dpsi/final_run_full_timeline \
  --workers 4
```

For another alternative, substitute the matching model name and input path
(`model_2ndinf`, `model_2nddiag`, `model_diag`, or `model_long`).

The engine applies the parameter transition in the same continuous simulation
and defers post-cutoff vaccination/import random draws until the transition.
This keeps the seeded event history through 2022-10-31 identical to the
training-only ABC run for the same `beta`, `diag`, and `seed`. A changed
diagnosis hazard also reschedules pending diagnoses for currently infectious
agents against their already-sampled recovery times. Diagnosis factors
multiply hazards: reinfection diagnosis uses
`diagnosis_rate * diag_2nd_factor`. Reinfection-duration changes apply when a
future infectious episode is scheduled, while the reinfection infectiousness
multiplier updates active second infections.

The grid fitter searches `beta` and `diag` while holding recovery gamma fixed
at `1 / (5 * scale_I)`. It averages replicate weekly diagnosis trajectories
and ranks candidates by Poisson trajectory log score:

```bash
python3 -m codes.scripts.explicit_network_simulator.fit_beta_diag \
  --beta-min 0.1 --beta-max 100 --diag-min 0.05 --diag-max 0.5 \
  --grid-points 12 --replicates 5 --workers 4 \
  --training-end-date 2022-10-31
```

The fitter defaults to the original `stochastic_model` training cutoff,
`2022-10-31`, and uses only observation weeks through that date.
The fitter writes the full parameter grid and the best-fit mean/95% simulation
interval trajectory. Its Poisson score is a practical pseudo-likelihood of the
replicate-mean trajectory, not the likelihood of the full stochastic process;
increase `--replicates` to reduce Monte Carlo noise. The prior beta/gamma
calibration interpreted the varying parameter incorrectly; rerun calibration
with beta/diag samples rather than comparing its old distances.
