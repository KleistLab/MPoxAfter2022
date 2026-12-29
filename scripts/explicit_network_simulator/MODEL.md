# Explicit temporal-network mpox model: implementation and assumptions

This document describes what the code in `codes/scripts/explicit_network_simulator`
does. It is an implementation reference, not a claim that every mechanism is
identical to either `HAS_final` or the original mean-field `stochastic_model`.
Where the implementation makes a choice that affects interpretation, it is
called out explicitly below.

## 1. Model overview and time convention

The simulator represents each person as an agent and each current sexual
contact as an explicit, undirected edge. A contact graph is generated and
changed during the run; it is not reconstructed from a fixed degree sequence
at every time step. Transmission can occur only across an edge that exists at
that time, except for import events, which seed infections independently of
the graph.

Time is measured in weeks. The engine is event-driven: it samples the next
network, transmission, import, vaccination, diagnosis, recovery, waning, or
behavior-return event and advances directly to that time. There is no weekly
time-step approximation for network formation or transmission. Weekly time
points are used for input schedules and reported output.

For the supplied inputs, the default population has 38,244 agents, the active
positive-degree subset of `population.csv`. The default fitting window ends on
2022-10-31, inclusive; that is 27 weekly observations from 2022-05-02 through
2022-10-31. In those weeks the supplied case file has 1,658 reported cases and
176 imports. The normal runner uses the selected parameter set's `end_date`
instead (for `model1`, that is 2025-12-31).

## 2. Inputs and how population columns are used

### Population

The default population input is
`codes/data/mpox_2022_paper/population2.csv`. It must have:

| Column | Use |
|---|---|
| `SEX_PARTNERS_MALE_ANAL_UNCODED` | Raw partner-degree category. Used to decide whether an agent can be an initial seed (`> 5`, strictly). |
| `mu_1` | Per-agent expected-degree weight for import targeting and the degree value written to event/output records. If absent, the code uses `SEX_PARTNERS_MALE_ANAL_UNCODED / 12`. |
| `lambda_plus` | Baseline individual edge-formation propensity. Pairwise edge formation uses products of the agents' current values. |
| `lambda_minus` | Individual edge-dissolution propensity. Pairwise dissolution uses the product of the two agents' values. |
| `MPX_VERHALTEN_REDUCED` | If present, initial reduced-behavior flag. |
| `MPX_VERHALTEN_STRONGLY_REDUCED`, `MPX_VERHALTEN_SOMEWHAT_REDUCED` | If the single reduced flag is absent, their Boolean union becomes the initial reduced-behavior flag. Both categories receive the same reduction factor in this implementation. |

The two `population2.csv` behavior flags are used as *initial* behavior
reduction, not as propensities for later spontaneous behavior changes. For the
provided data, their union exactly matches `MPX_VERHALTEN_REDUCED` on the
positive-degree rows of `population.csv`. The simulator does not separately
model “strong” and “somewhat” reductions.

`MPX_VACC_STATUS_1` is not treated as prior vaccination. All agents start
without vaccine-derived immunity; only the supplied dose schedule vaccinates
them. Zero-degree agents in the current population input are not simulated.
In the supplied `population2.csv`, 13,361 agents (34.94%) have the initial
reduced-behavior flag.

`mu_1` and the raw partner-degree category are distinct quantities in this
model. In particular, the raw category is **not** the instantaneous degree of
the generated graph. The graph's actual degree is random and changes as edges
form and dissolve. The supplied `mu_1` values are approximately calibrated to
`lambda_plus[i] * sum(lambda_plus)` at baseline, but the exact stationary
expected degree under the pair rates is the sum of pairwise edge
probabilities. Behavior reductions also change the graph's expected degree.

The official Python runner and fitter pass the raw partner-degree values
separately to the engine and use the strict seed criterion `raw_degree > 5`.
For backward compatibility, a direct low-level call to `simulate` that omits
the optional `seed_degrees` argument instead treats agents with positive
`degrees` as seed-eligible. Use the Python runner/fitter or pass
`seed_degrees` explicitly to preserve the `> 5` rule.

### Case and intervention timelines

The default case file is `codes/data/berlin_mpox_all.csv`. Required columns are
`start_date_week`, `reported_cases`, `first_dosis`, and `second_dosis`.
`imports_reported` is also required and used when the selected model enables
imports. Rows are sorted by week start and filtered inclusively at the
effective end date. Missing counts are treated as zero; negative outcome
counts are rejected.

The beta/diag fitter has its own `--training-end-date` option, defaulting to
`2022-10-31` to match the original `stochastic_model` calibration window. The
case, vaccination, and import arrays are all truncated to that same window;
the simulator is run for the number of retained weekly rows. This cutoff does
not alter the runner's default model horizon.

## 3. Temporal network generation

### Pairwise contact process

For every unordered pair of distinct agents `(i, j)`, the intended contact
process is a two-state continuous-time Markov chain:

* If the edge is absent, its formation rate is
  `a_ij = lambda_plus_current[i] * lambda_plus_current[j]`.
* If the edge is present, its dissolution rate is
  `b_ij = lambda_minus[i] * lambda_minus[j]`.

If these rates are constant, the stationary probability that this pair has an
edge is `a_ij / (a_ij + b_ij)` when the denominator is positive. When both
rates are zero, no edge is created by that pair in this implementation.

The graph is simple and undirected: self-edges and duplicate edges are
prevented. There is no fixed-degree constraint, no prescribed partner
matching, no assortativity rule beyond the individual edge propensities, and
no per-person cap on simultaneous edges. The edge process therefore produces
fluctuating realized degrees rather than guaranteeing a given `k` contacts in
each week.

### Efficient event sampling

The engine does not keep a separate clock for every possible pair. It samples
aggregate edge proposals at rate
`0.5 * (sum(lambda_plus_current)^2 - sum(lambda_plus_current^2))`, then samples
two distinct endpoints with probability proportional to their current
`lambda_plus`. Proposals for an edge that already exists are discarded. This
aggregate proposal/thinning procedure gives each absent pair its specified
pairwise formation rate. A newly formed edge receives a dissolution event
with exponential rate `lambda_minus[i] * lambda_minus[j]`.

`lambda_minus` is fixed for an agent throughout a run. Changes in behavior,
diagnosis, recovery, or vaccination change `lambda_plus_current` and therefore
future edge formation. Diagnosis immediately removes every edge incident to
the diagnosed agent. Those removals are written to `network_events` at the
diagnosis time; pending natural-dissolution events for those edges are ignored.
Other behavior, recovery, and vaccination changes do not immediately delete
existing edges or change their assigned dissolution times.

At each simulation step, the engine sums the ordinary-transmission rate, the
aggregate network-birth rate, and the pending-import infection rate. It draws
an exponential waiting time from their sum and selects which stochastic event
occurred in proportion to those component rates. The next pre-scheduled event
(for example an edge death, incubation completion, vaccination, diagnosis,
recovery, waning, import-force event, or snapshot) is compared with that draw;
the earlier event is processed. Individual edge deaths and disease/calendar
events are held in a time-ordered priority queue.

### Initial network and warm-up

At construction, initial behavior reductions are applied to `lambda_plus`.
The graph then starts empty and evolves for `network_warmup` weeks before
epidemic initialization. The engine default is 5 weeks; the supplied HAS
parameter set does not override it. No infections, imports, vaccination, or
behavior-return events happen during warm-up. Warm-up edge events have negative
times if network logging is enabled; the outbreak clock is then reset to zero.

This is a finite warm-up from an empty graph, not a draw guaranteed to be at
stationarity. For fixed pair rates, a pair's edge probability after finite
warm-up time `w` is
`(a_ij / (a_ij + b_ij)) * (1 - exp(-(a_ij + b_ij) * w))`, assuming
`a_ij + b_ij > 0`. Thus the initial graph can have fewer edges than the
stationary graph, particularly for slow-forming pairs. Behavior reductions
are already active during warm-up.

The `mean_network_degree` trajectory column is `2 * edge_count / population
size` at that snapshot. It is the realized graph degree averaged over all
simulated agents, not `mu_1`.

## 4. Initial infections and seeding

The supplied HAS base parameters set `I0 = 2`. The official runner/fitter
selects these agents uniformly without replacement from agents whose raw
`SEX_PARTNERS_MALE_ANAL_UNCODED` value is greater than 5. This is a strict
threshold; degree exactly 5 is not eligible. In the supplied population there
are 7,348 eligible agents. The selection is uniform within that eligible pool,
not additionally weighted toward the highest-degree agents. If fewer eligible
agents exist than `I0`, the engine errors instead of lowering the threshold.

For `I0 = 2`, one selected agent starts exposed and one starts infectious:
the exposed count is `ceil(I0 / 2)` and the initially infectious count is
`floor(I0 / 2)`. Both are first infections. The initially exposed agent gets
the ordinary incubation delay; the initially infectious agent gets the
ordinary diagnosis/recovery scheduling immediately. Initial infections are
not counted as imports and have no transmission source.

This high-degree rule is a deliberate current model choice and is not the
original mean-field script's seeding distribution, which drew initial cases
from the nonzero-degree population. Consequently, this change affects early
transmission and is one reason fitted beta values should not be compared
numerically with the mean-field beta without recalibration.

## 5. Infection pressure and transmission

Each active infectious agent has an infectiousness weight `q`: it is zero
before the incubation period ends, one during a first infectious period, and
`infectiousness_2nd_factor` during a second infectious period. Diagnosis sets
it to zero.

For a susceptible target `i`, the engine maintains

`target_weight[i] = susceptibility[i] * sum(q[j] for active neighbors j)`.

Ordinary transmission events occur at total rate
`beta * sum(target_weight)`. A target is sampled proportional to its
`target_weight`; then an infectious neighbor is sampled proportional to that
neighbor's `q`. Thus each current infectious-to-susceptible edge contributes
rate `beta * susceptibility[target] * infectiousness[source]`. The graph is
undirected, but transmission direction is from infectious source to
susceptible target. Infection does not require an additional per-contact
Bernoulli rejection.

On infection, an agent is removed from susceptibility and enters an exposed
state for an ordinary transmission. If their previous state was a waned
post-infection or post-vaccine state, this is treated as a second infection.
The infection event is logged, and a transmission-tree record is written when
logging is enabled.

## 6. Imports

When imports are enabled, each `imports_reported` count schedules that many
import-force events at `week + U * 0.05`, where `U` is uniform on `[0, 1)`.
The event increments a pending-import counter; it does not immediately infect
someone.

Pending imports add a separate infection hazard:

`beta * pending_imports * import_sampler_total / total_degree`,

where each eligible target's import weight is
`susceptibility[i] * degrees[i]`. An import infection therefore selects a
susceptible target degree-proportionally (and susceptibility-proportionally),
without requiring an active contact edge. The pending counter is decremented
when the import infection occurs. If no eligible target has positive weight,
the import remains pending; if the run ends first, it is unused. Because
`beta` multiplies this hazard too, an import-force event is not guaranteed to
produce an infection within the observation window.

An imported infection starts infectious immediately; it has no incubation
period. Its recovery duration uses the same duration sampler as other
infections, including `dpsi` for infections after waning and
`long_mpox_prob` for the long-duration alternative. Its diagnosis time is
sampled uniformly between zero and that recovery duration, so imported
infections are scheduled for diagnosis before recovery regardless of the
ordinary `diagnosis_rate`. They are recorded with source `-1`.

## 7. Disease progression

### Ordinary infection

An ordinary infection proceeds as follows:

1. **Exposure:** a first infection enters `E1`; an infection after waned
   immunity enters `E2`. Infectiousness is zero.
2. **Incubation completion:** an Erlang-1 duration with scale `scale_E` is
   sampled. Its mean is `scale_E` weeks (one week with the supplied
   `scale_E=1`). On completion, `E1 -> I1` or `E2 -> I2`; the infectiousness weight is set to 1 or
   `infectiousness_2nd_factor`.
3. **Diagnosis and recovery scheduling:** at the start of infectiousness, a
   recovery duration and an independent diagnosis delay are sampled. The
   diagnosis delay is exponential with rate `diagnosis_rate` per week. If it
   is shorter than recovery, diagnosis and the already-sampled recovery are
   both queued. Otherwise only undiagnosed recovery is queued.
4. **Diagnosis, if scheduled first:** infectiousness becomes zero and the
   agent enters `D`. Their edge-formation propensity is multiplied by
   `diagnosis_behaviour_factor` (default 0), and every current edge to that
   agent is dissolved immediately. Recovery still occurs at the original
   sampled recovery time.
5. **Recovery:** the agent enters `RI`, stops transmitting, and receives a
   sampled infection-immunity waning time.

Diagnosis is not a separate “recovery clock”: it does not restart or shorten
the recovery duration. The event is ignored if the agent's infection ID or
current disease state no longer matches the queued event, preventing stale
events from acting on a later infection.

The original `stochastic_model/full_model.py` is inconsistent for incubation:
its ordinary infection event definition uses an exponential wait with
`scale_E=1` (Erlang shape 1), but its initial exposed seeds are explicitly
sampled with Erlang shape 3. This engine uses the requested shape-1,
rate-1-per-week incubation for both initial exposed seeds and subsequent
ordinary infections, so both have a one-week mean. Imported infections still
start infectious immediately and skip incubation.

The internal states have the following meanings. Susceptibility is a
multiplicative factor on infection hazard; infectiousness is the source weight
`q` used for transmissions:

| State | Meaning | Susceptibility | Infectiousness |
|---|---|---:|---:|
| `SUSCEPTIBLE` (`S`) | Never infected, not behavior-reduced or vaccinated | 1 | 0 |
| `REDUCED` | Initially behavior-reduced and still susceptible | 1 | 0 |
| `EXPOSED_1` (`E1`) | First infection, incubation in progress | 0 | 0 |
| `INFECTIOUS_1` (`I1`) | First infection, infectious | 0 | 1 |
| `DIAGNOSED` (`D`) | Diagnosed; infection still active but isolated | 0 | 0 |
| `RECOVERED_IMMUNE` (`RI`) | Recovered; waiting for infection-immunity waning | 0 | 0 |
| `SUSCEPTIBLE_POST_INFECTION` (`S2I`) | Infection immunity waned | `1 - ve_I` | 0 |
| `VACCINATED` (`RV`) | Active first- or second-dose vaccine state | 0 | 0 |
| `SUSCEPTIBLE_POST_VACCINE` (`S2V`) | Vaccine immunity waned | `1 - ve` | 0 |
| `EXPOSED_2` (`E2`) | Second-or-later infection, incubation in progress | 0 | 0 |
| `INFECTIOUS_2` (`I2`) | Second-or-later infection, infectious | 0 | `infectiousness_2nd_factor` |

Behavior reduction is tracked separately from the disease state. Therefore an
initially reduced agent can move from `REDUCED` to `E1`/`I1` while retaining
reduced edge formation until recovery or vaccination. A later infection after
waning remains in the second-infection process (`E2`/`I2`).

### Infectious duration and gamma

For first infections, the default recovery duration is Erlang-5 with scale
`1 / (5 * gamma)`, so its mean is `1 / gamma` weeks. Gamma is therefore a
recovery-rate parameter in inverse weeks; larger gamma means shorter mean
infectious duration. For second infections the scale is divided by `dpsi`, so
their mean duration is `1 / (gamma * dpsi)`. This includes breakthrough
infections after vaccine immunity wanes as well as infections after
infection-derived immunity wanes.

This is non-exponential infectious duration (Erlang-5), but the distribution
family is fixed in the engine. Gamma changes its mean; it does not choose an
arbitrary distribution. If `long_mpox_prob` is positive, each infection
episode—including imported cases—has that probability of replacing its
ordinary Erlang duration with a uniform duration between `long_mpox_min_days`
and `long_mpox_max_days` (defaults 28 and 180 days). That duration is in days
and is converted to the model's time unit using `days_per_time_unit` (7 days
per week by default). For ordinary infections, diagnosis is independently
sampled against the resulting recovery time; imported cases retain their
special diagnosis-before-recovery rule.

### Initial disease parameters

For the supplied `model1`/`model2022` settings, the relevant values are:

| Parameter | Default | Meaning |
|---|---:|---|
| `I0` | 2 | Initial agents; one exposed and one infectious. |
| `scale_E` | 1 week | Erlang-1 incubation scale; mean 1 week (rate 1/week). |
| `scale_I` | 0.4 week | Used by the sample runner when a sample has no gamma; gives `gamma = 1 / (5 * scale_I) = 0.5/week`. |
| `dpsi` | 1 | Divides the Erlang duration scale for second infections; values above 1 shorten their mean duration. |
| `infectiousness_2nd_factor` | 1 | Relative infectiousness of second infections. |
| `diag_factor` | 1 | General diagnosis-hazard multiplier used for the post-cutoff diagnosis rate. |
| `diag_2nd_factor` | 1 | Multiplier on the diagnosis hazard for second-or-later infections. |
| `diagnosis_rate` | 0.1036/week | Generic runner fallback; a sample `diag` column overrides it. |
| `long_mpox_prob` | 0 | Probability of using the long-duration alternative. |

These factors multiply diagnosis hazards: a reinfection has hazard
`diagnosis_rate * diag_2nd_factor`, not the inverse of that product.
`diag_factor` rescales the post-cutoff general diagnosis rate; an explicit
`diag2` sample column supplies that post-cutoff rate directly and takes
precedence over `diag_factor`. A `long_mpox_prob` draw replaces the regular
Erlang duration, so it supersedes `dpsi` for episodes selected as long
spreaders.

Calibration varies infection rate `beta` and diagnosis hazard `diag`;
recovery gamma is fixed at `1 / (5 * scale_I)`. Diagnosis values are inverse
weeks and are not probabilities bounded by one. The generic runner still
accepts an explicit `gamma` column for other workflows, but the ABC
calibration rejects it to prevent accidentally varying recovery duration.

### Parameters carried over from the legacy model

The Python wrapper maps selected legacy parameters into the engine; it does
not pass every key in the legacy parameter dictionary. `share0`, `end_date`,
`imports`, `bc_off`, and `vacc_off` are handled by the input loader. `diag`
and `diag_factor` are handled by the runner. `scale_I` supplies the fixed
gamma in ABC and grid calibration; the generic runner derives gamma from
`scale_I` when a sample has no explicit gamma.

The following legacy fields currently do not change the explicit engine:
`initial_behaviour_reduction` (agent flags are used instead),
`time_dependent_diagnosis` (diagnosis is constant-rate; setting this flag does
not enable adaptive diagnosis), `ve_factor`, and `finf`. In the supplied model
sets, `time_dependent_diagnosis` is false, and `ve_factor`/`finf` are not needed
by the implemented immunity calculation. Engine defaults not set by the
legacy parameter file include a 5-week network warm-up,
`diagnosis_behaviour_factor=0`, `infectiousness_2nd_factor=1`, and
`initial_seed_min_degree=5`.

## 8. Immunity and waning

The engine uses three discrete, non-Markovian waning distributions, each
precomputed at integer-week delays from week 0 through week 207. For a waning
type with initial antibody concentration `x0` and fast-component fraction
`f`, concentration at integer week `t` is

`C(t) = x0*f*exp(-delta_s*t) + x0*(1-f)*exp(-delta_l*t)`.

Efficacy is computed as `C / (C + ic50)`, and the waning CDF table is
`1 - efficacy`. A uniform random value is inverted through that table to
choose an integer-week delay. If the draw exceeds the final table value, the
delay is 208 weeks. Because the table includes week zero, a zero-week waning
delay is possible.

| Event | `x0` | Fraction | Source of values |
|---|---|---|---|
| First-dose vaccine waning | `x01` | `f1` | Vaccine parameters |
| Second-dose vaccine waning | `x02` | `f2` | Vaccine parameters |
| Infection-derived waning | `x0inf` | `f2` | Infection parameters |

The supplied values are `x01=80`, `x02=673`, `x0inf=1500`, `f1=0.89`,
`f2=0.94`, `delta_s=0.23`, `delta_l=0.0028`, and `ic50=23.980360677`.

There are separate fully protected and post-waning states:

* `RI` is fully protected from infection until its waning event, then becomes
  `S2I`.
* `RV` is fully protected while active, then becomes `S2V`.
* `S2I` has susceptibility `1 - ve_I`; `S2V` has susceptibility `1 - ve`.
  These factors apply **after** the waning event and remain the same until the
  next infection.

In the supplied model parameters `ve=0` and `ve_I=0`. Thus these post-waning
states are fully susceptible by default. In this implementation, `ve` and
`ve_I` do not reduce susceptibility while the agent is in active `RV` or `RI`;
those states have zero susceptibility until waning. This is the exact current
code behavior and should not be confused with a continuously decaying
per-agent efficacy curve.

Every infection after the first enters the second-infection process (`E2`,
`I2`) and receives the `dpsi` recovery-duration and
`infectiousness_2nd_factor` settings. Further infections after another waning
event continue to use this second-infection process; there is no third-or-later
infection parameter set.

## 9. Behavior reduction and diagnosis isolation

### Initial behavior

An initial reduced-behavior agent starts in `REDUCED`, remains fully
susceptible, and has `lambda_plus_current = brf * lambda_plus_baseline`.
`lambda_minus` is unchanged. With the supplied `brf=0.0312755148`, the
agent's edge-formation propensity is about 3.13% of baseline. Because pair
formation uses a product of the two agents' propensities, a reduced agent's
formation rate with an unreduced agent is multiplied by `brf`, while the rate
between two reduced agents is multiplied by `brf^2`. Existing edges are not
removed when behavior is reduced.

At initialization, each reduced agent is scheduled for a possible return at
`10 + Exponential(return_rate)` weeks. With `return_rate=0.03/week`, the
mean additional wait after week 10 is 33.33 weeks; this is not a deterministic
return at week 10. The event returns an agent only if they are still in
`REDUCED` and not isolated. If the event arrives while the agent is in another
state it is discarded. An initially reduced agent who becomes infected keeps
their reduced edge-formation rate through that infection; recovery restores
baseline propensity. Vaccination also restores baseline propensity. No new
spontaneous behavior-reduction events are generated after initialization.

If the selected model has `bc_off=True`, the loader clears all initial
reduced-behavior flags. The default `model1` has behavior enabled.

The legacy scalar `initial_behaviour_reduction` in
`stochastic_model/parameters.py` is not used to select agents in this
implementation; the agent-level population flag is authoritative. Likewise,
the `strongly` and `somewhat` columns do not receive different strengths.

### Diagnosis

Diagnosis immediately stops infectiousness. It also sets the person's
edge-formation propensity to
`diagnosis_behaviour_factor * lambda_plus_baseline`; the engine default is
zero. At the same simulation time, all of the person's current edges are
removed and recorded as edge-removal events in the separate network log. The
person stays diagnosed and noninfectious until the previously sampled recovery
time. Recovery restores baseline edge formation and clears the isolation flag;
new contacts may then form through the ordinary network process.

The diagnosis behavior factor is distinct from the initial behavior factor:
`brf` controls initially reduced agents, whereas
`diagnosis_behaviour_factor` controls diagnosed agents. A diagnosed person
does not become infectious again during that infection.

## 10. Vaccine distribution and dose handling

### Scaling the full-population timeline

The dose timelines are read from `first_dosis` and `second_dosis`. They are
scaled week by week by `1 - share0`, then rounded with NumPy's `rint`, matching
the original mean-field script's adjustment from the full-population timeline
to the active population. For the supplied parameters,
`share0 = 21150 / 59394`, so the scale is approximately `0.6439034`.

For the supplied data through 2022-10-31, the raw timelines total 15,751 first
doses and 3,246 second doses; the scaled weekly schedules total 10,143 and
2,090, respectively. If the selected model has `vacc_off=True`, both
schedules are instead set to zero.

### Who is assigned a first-dose appointment

Before the run begins, the engine builds a list of agents who are currently
`SUSCEPTIBLE` or `REDUCED` (after the two initial infections have been
assigned). It goes through the first-dose count for each week and randomly
selects agents uniformly without replacement from that list. Each selected
agent is assigned at most one first-dose event, scheduled uniformly within
that week (`week + U`). This is not risk-prioritized or degree-prioritized
vaccination, and it does not use `MPX_VACC_STATUS_1`.

Appointment recipients are chosen at the beginning of the simulation, not
reselected when the appointment date arrives. At the appointment, the agent
must still have the expected susceptible/reduced status. If the agent has
become infected or otherwise changed status, the dose is rejected and not
reassigned to another person. If the initial eligible pool is exhausted,
remaining first-dose counts are not scheduled.

An accepted first dose changes the agent to `RV` (active vaccinated state),
removes their reduced-behavior flag, and restores baseline edge-formation
propensity. While `RV`, susceptibility is zero in the current implementation.

### Second doses and vaccine waning

When a first dose is administered, the engine looks for the earliest
remaining second-dose slot from `floor(dose_time)+2` through
`floor(dose_time)+4` weeks, inclusive. It consumes one count from that week's
second-dose schedule and assigns the same recipient a second-dose appointment
uniformly within that week. If no such slot exists, the recipient is scheduled
to wane according to the first-dose waning distribution.

An accepted second dose requires the recipient still to be in `RV`. It keeps
the agent in `RV` and starts a fresh second-dose waning time. If the second
dose appointment occurs when the agent is no longer in `RV`, it is rejected;
the consumed slot is not restored and the prior first-dose waning timer is
not reinstated. These are consequences of the current event scheduling logic.

After vaccine waning, `RV -> S2V`; the agent becomes eligible for infection
again with susceptibility `1 - ve` and is treated as having a second-round
infection if infected. With default `ve=0`, susceptibility after waning is
one.

## 11. Fitting beta and diagnosis rate

`fit_beta_diag.py` performs a rectangular grid search. By default it fits
only observations through 2022-10-31, searches beta from 0.1 to 100/week and
diagnosis hazard `diag` from 0.05 to 0.5/week, uses 12 grid points per
parameter and 3 replicates per candidate, and fixes recovery gamma at
`1 / (5 * scale_I)`. All candidates use the same set of replicate seeds from
the fitter's master seed.

For each candidate, the fitter calculates weekly diagnosis counts for each
replicate, averages those trajectories, and scores the mean trajectory with
a Poisson log score:

`sum_t [ observed_t*log(mean_t) - mean_t - log(observed_t!) ]`.

This is a practical pseudo-score, not the likelihood of the full
network/disease stochastic process. It evaluates a replicate-mean trajectory;
it does not model overdispersion or temporal correlation, and the reported
replicate quantiles are not parameter confidence intervals. The fitter only
uses the chosen training window; it does not report a holdout evaluation.

The latest exploratory wide-beta run used 9 points over beta 10–100, 9 points
over gamma 0.1–1.5, and 5 replicates per candidate. It predates the correction
to shape-1 incubation and therefore does not calibrate the current engine. Its
best grid candidate was beta 55/week and gamma 0.8/week, but its mean
trajectory predicted about 819 diagnoses against 1,658 observed in the
27-week training window. That was a poor fit and **must not be treated as a
validated estimate**; rerun calibration before using beta/gamma estimates
from the corrected model. The old outputs are in
`codes/results/explicit_network/fits/model1_through_2022-10-31_widebeta/`.

Beta values from this explicit-edge model are not directly comparable to
mean-field beta values: the explicit process applies beta per active edge,
whereas the mean-field model uses an aggregate force of infection. Initial
high-degree seeding, behavior-dependent edge formation, network warm-up,
diagnosis rate, and the contact-rate calibration all affect the fitted scale.

## 12. Outputs and event codes

The runner's `--final_run` output includes `result_<index>.csv`, a
legacy-compatible event file (`time`, `event`, `degree`, `inf_id`) containing
all disease/intervention events, including diagnoses, vaccinations, recoveries,
and immunity waning. It also writes `events_<index>.csv` with additional
agent/source columns, a transmission list, and a weekly trajectory. Network
events are not included in either disease-event file. If network logging is
requested, the separate `network_events_<index>.csv` uses event `1` for edge
formation and `-1` for edge removal; diagnosis-time dissolutions appear there.
Warm-up network events use negative times.

The disease event log columns are `time`, `event`, `agent`, `source`, `degree`,
and `infection_id`. `degree` in this log is the `mu_1`/fallback degree weight,
not the raw seed-degree category and not the current graph degree. Principal
event codes are:

| Code | Meaning |
|---:|---|
| 1 | Infection from ordinary susceptible state |
| 2 | Infection from initially reduced-behavior state |
| 3 | Infection after waned infection immunity |
| 4 | Infection after waned vaccine immunity |
| 101–104 | Corresponding imported infections (codes 1–4 plus 100) |
| 5 | Successful initial behavior return |
| 6, 10 | Completion of first/second incubation |
| 7, 11 | Undiagnosed recovery after first/second infection |
| 8, 12 | Diagnosis during first/second infection |
| 9 | Recovery after diagnosis |
| 13, 14 | First dose to susceptible/reduced agent |
| 15 | Second dose |
| 16 | Infection immunity waned |
| 17 | Vaccine immunity waned |
| 18 | Import-force event entered the pending counter |

Rejected vaccine events are recorded as codes 113–115. Initial seeds have
infection event records but no transmission-tree source. In the transmission
list, source `-1` denotes an import.

The trajectory is snapshotted at time zero, integer-week boundaries, and the
requested final time. It reports compartment counts, cumulative infections
and diagnoses, edge count, and realized mean network degree. Susceptible
includes `S`, `REDUCED`, `S2I`, and `S2V`; exposed and infectious include both
infection rounds; vaccinated counts only agents currently in `RV`; recovered
counts only agents currently in `RI`. Weekly simulated cases for fitting are
differences in cumulative diagnoses between adjacent snapshots.

The low-level simulation result also returns the total number of distinct
agents who have ever been vaccinated or recovered (`total_immunized`), the
number of processed stochastic/queued events, and the final edge count.

## 13. Important limitations and assumptions

The following are part of the current model, not omitted implementation
details:

1. Contacts are generated from independent pairwise rates, not observed
   partnerships or a fixed-degree network. `mu_1` does not force the realized
   graph degree to equal that value.
2. The supplied strong/somewhat behavior flags are collapsed to one initial
   Boolean state and one common `brf`; there are no later spontaneous
   behavior-change events.
3. First-dose recipients are selected uniformly at run initialization.
   Eligibility flags, risk ranking, and replacement of missed appointments
   are not modeled.
4. Active vaccine and infection-immunity states fully block infection until
   their sampled waning event. `ve` and `ve_I` only affect susceptibility
   after that event, as described above.
5. Imported cases skip incubation and are diagnosed before recovery. Import
   timing adds a pending force; an import count is not an unconditional
   immediate infection.
6. Ordinary reports are represented by diagnosis events. The diagnosis rate
   is fixed during beta/gamma fitting unless the user changes it explicitly.
7. Incubation is Erlang-1 (exponential) and infectious duration is Erlang-5,
   optionally replaced by the configured uniform long-duration draw. Gamma
   does not choose the distribution family.
8. The official pipeline starts with two high-raw-degree agents; custom
   low-level API calls that omit `seed_degrees` use the documented
   positive-`degrees` fallback instead.
9. The initial graph is obtained by finite warm-up from an empty graph; it is
   not guaranteed to be stationary.
10. The current October 2022 beta/gamma fit is demonstrably poor. A numerical
    optimizer or a denser grid cannot correct a model/input mismatch; fitted
    parameters should not be reported as final until the trajectory mismatch
    is resolved.

## 14. Running the code

Build the native C++ engine from the repository root:

```bash
python3 -m pip install -r codes/scripts/explicit_network_simulator/requirements-build.txt
cd codes/scripts/explicit_network_simulator
python3 setup.py build_ext --inplace
cd ../../..
```

Run the beta/diag grid fit with the default training cutoff:

```bash
python3 -m codes.scripts.explicit_network_simulator.fit_beta_diag \
  --beta-min 0.1 --beta-max 100 --diag-min 0.05 --diag-max 0.5 \
  --grid-points 12 --replicates 3 --workers 4
```

Override the cutoff with `--training-end-date YYYY-MM-DD`. Run parameter
samples through the full selected model horizon with:

```bash
python3 -m codes.scripts.explicit_network_simulator.runner \
  0 100 model1 calibration --workers 4
```

For an input CSV with `beta`, `diag`, and `seed` columns, calculate distances
to the observed cases through 2022-10-31 by default:

```bash
python3 -m codes.scripts.explicit_network_simulator.abc_smc \
  0 100 model1 calibration --workers 4
```

`abc_smc_full_timeline.py` evaluates those same samples across the full
observation timeline. Optional hypothesis columns are applied at the
parameter-change date, which defaults to 2022-10-31:

| Hypothesis | Sample column | Explicit-network effect |
|---|---|---|
| General diagnosis rescaling (`model_diag`) | `diag_factor` (or absolute `diag2`) | After the cutoff, multiplies the general diagnosis hazard by `diag_factor`; `diag2`, when present, replaces that post-cutoff hazard directly. |
| Reinfection diagnosis rescaling (`model_2nddiag`) | `diag_2nd_factor` | After the cutoff, multiplies diagnosis hazard for second-or-later infections; it does not change first-infection diagnosis. |
| Reinfection infectiousness (`model_2ndinf`) | `infectiousness_2nd_factor` | After the cutoff, sets the infectiousness weight of second-or-later infections, including currently infectious episodes. |
| Reinfection duration (`model_dpsi`) | `dpsi` | After the cutoff, changes the Erlang-5 duration scale for second-or-later infection episodes scheduled thereafter, including vaccine-breakthrough infections. It does not redraw durations already scheduled. |
| Long spreader probability (`model_long`) | `long_mpox_prob` | After the cutoff, gives each newly scheduled infection episode this probability of a uniform infectious duration from 28 through 180 days, including imported infections. |

These hypothesis columns are optional; when absent, the selected model's
post-cutoff setting is retained. An optional `seed2` reseeds the post-change
simulation. The engine defers future vaccination/import random draws until
the switch, preserving the identical seeded history before the switch.
Changed diagnosis hazards reschedule pending diagnosis events for currently
infectious agents against their already-sampled recovery times. A changed
reinfection-infectiousness multiplier also updates active second-round
infections.

This writes `index`, `distance`, and `distance_cum` to
`codes/results/explicit_network/model1/calibration/result_0_100.csv`.
`distance` is the Euclidean norm of the weekly observed-minus-simulated
diagnosis counts; `distance_cum` is the Euclidean norm of the difference
between their cumulative sums. Set `--case-cutoff YYYY-MM-DD` to change the
inclusive last observation date. Progress reports the completed and total
sample counts after every run. The sample file may be selected with
`--input PATH`.

See `README.md` for the concise command reference and output-path options.
