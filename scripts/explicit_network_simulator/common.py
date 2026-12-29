"""Shared input loading and conversion helpers for explicit-network runs."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))
from scripts.stochastic_model.parameters import parameter_sets  # noqa: E402


def load_population(path):
    population = pd.read_csv(path)
    required = {
        "SEX_PARTNERS_MALE_ANAL_UNCODED",
        "lambda_plus",
        "lambda_minus",
    }
    missing = required.difference(population.columns)
    if missing:
        raise ValueError(
            f"population file is missing required columns: {', '.join(sorted(missing))}"
        )

    degree_column = (
        "mu_1" if "mu_1" in population else "SEX_PARTNERS_MALE_ANAL_UNCODED"
    )
    degree = population[degree_column].to_numpy(dtype=float)
    if degree_column == "SEX_PARTNERS_MALE_ANAL_UNCODED":
        degree /= 12.0

    if "MPX_VERHALTEN_REDUCED" in population:
        reduced = population["MPX_VERHALTEN_REDUCED"].fillna(0).to_numpy(dtype=bool)
    else:
        reduced = np.zeros(len(population), dtype=bool)
        for column in (
            "MPX_VERHALTEN_STRONGLY_REDUCED",
            "MPX_VERHALTEN_SOMEWHAT_REDUCED",
        ):
            if column in population:
                reduced |= population[column].fillna(0).to_numpy(dtype=bool)

    return {
        "degrees": degree,
        "seed_degrees": population[
            "SEX_PARTNERS_MALE_ANAL_UNCODED"
        ].to_numpy(dtype=float),
        "lambda_plus": population["lambda_plus"].to_numpy(dtype=float),
        "lambda_minus": population["lambda_minus"].to_numpy(dtype=float),
        "behaviour_reduced": reduced.astype(np.int32),
    }


def load_simulation_inputs(
    model, population_path=None, cases_path=None, case_cutoff=None
):
    if model not in parameter_sets:
        raise ValueError(
            f"unknown model {model!r}; available: {', '.join(sorted(parameter_sets))}"
        )
    fixed_parameters = dict(parameter_sets["model2022"])
    fixed_parameters.update(parameter_sets[model])

    population_path = population_path or (
        CODE_ROOT / "data" / "mpox_2022_paper" / "population2.csv"
    )
    cases_path = cases_path or CODE_ROOT / "data" / "berlin_mpox_all.csv"
    population = load_population(population_path)
    if len(population["degrees"]) == 0:
        raise ValueError("population file contains no agents")

    cases = pd.read_csv(cases_path)
    required = {"start_date_week", "reported_cases", "first_dosis", "second_dosis"}
    if fixed_parameters.get("imports", False):
        required.add("imports_reported")
    missing = required.difference(cases.columns)
    if missing:
        raise ValueError(
            f"case file is missing required columns: {', '.join(sorted(missing))}"
        )

    dates = pd.to_datetime(cases["start_date_week"], errors="raise")
    end_date = pd.Timestamp(
        case_cutoff if case_cutoff is not None else fixed_parameters["end_date"]
    )
    cases = (
        cases.assign(_timeline_date=dates)
        .loc[dates <= end_date]
        .sort_values("_timeline_date")
        .drop(columns="_timeline_date")
        .reset_index(drop=True)
    )
    if cases.empty:
        raise ValueError("no case weeks remain after applying the model end_date")
    if fixed_parameters.get("bc_off", False):
        population["behaviour_reduced"] = np.zeros(len(population["degrees"]), dtype=np.int32)

    share0 = float(fixed_parameters.get("share0", 0.0))
    if not 0.0 <= share0 <= 1.0:
        raise ValueError("share0 must be between 0 and 1")
    vaccination_scale = 1.0 - share0
    result = {
        **population,
        "fixed_parameters": fixed_parameters,
        "cases": cases,
        "observed": cases["reported_cases"].fillna(0).to_numpy(dtype=int),
        "vaccination_first": (
            np.zeros(len(cases), dtype=np.int32)
            if fixed_parameters.get("vacc_off", False)
            else np.rint(
                cases["first_dosis"].fillna(0).to_numpy(dtype=float)
                * vaccination_scale
            ).astype(int)
        ),
        "vaccination_second": (
            np.zeros(len(cases), dtype=np.int32)
            if fixed_parameters.get("vacc_off", False)
            else np.rint(
                cases["second_dosis"].fillna(0).to_numpy(dtype=float)
                * vaccination_scale
            ).astype(int)
        ),
        "imports": (
            cases["imports_reported"].fillna(0).to_numpy(dtype=int)
            if fixed_parameters.get("imports", False)
            else np.zeros(len(cases), dtype=np.int32)
        ),
        "horizon": len(cases),
    }
    if np.any(result["observed"] < 0):
        raise ValueError("reported case counts must be non-negative")
    return result


def engine_parameters(fixed_parameters, *, record_events, record_transmissions,
                      record_network_events=False):
    keys = (
        "I0",
        "scale_E",
        "brf",
        "return_rate",
        "ve",
        "ve_I",
        "dpsi",
        "diag_2nd_factor",
        "infectiousness_2nd_factor",
        "long_mpox_prob",
        "long_mpox_min_days",
        "long_mpox_max_days",
        "days_per_time_unit",
        "x01",
        "x02",
        "x0inf",
        "f1",
        "f2",
        "delta_s",
        "delta_l",
        "ic50",
        "network_warmup",
        "diagnosis_behaviour_factor",
        "max_events",
    )
    parameters = {key: fixed_parameters[key] for key in keys if key in fixed_parameters}
    parameters["initial_seed_min_degree"] = float(
        fixed_parameters.get("initial_seed_min_degree", 5.0)
    )
    parameters["record_events"] = bool(record_events)
    parameters["record_transmissions"] = bool(record_transmissions)
    parameters["record_network_events"] = bool(record_network_events)
    return parameters


TRAJECTORY_COLUMNS = [
    "time",
    "susceptible",
    "exposed",
    "infectious",
    "diagnosed",
    "recovered",
    "vaccinated",
    "cumulative_infections",
    "cumulative_diagnoses",
    "edge_count",
    "mean_network_degree",
]
