"""Run parameter samples through the HAS / mean-field simulator for ABC-SMC."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

import tracemalloc
tracemalloc.start()

if __package__:
    from .simulator import HASMeanFieldSimulator
else:
    from simulator import HASMeanFieldSimulator


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from scripts.stochastic_model.parameters import parameter_sets  # noqa: E402


PARAMETER_COLUMNS = {
    "i0": "I0",
    "I0": "I0",
    "scale_E": "scale_E",
    "scale_I": "scale_I",
    "dpsi": "dpsi",
    "ve": "ve",
    "ve_I": "ve_I",
    "brf": "brf",
    "return_rate": "return_rate",
    "long_mpox_prob": "long_mpox_prob",
    "infectiousness_2nd_factor": "infectiousness_2nd_factor",
    "delta_s": "delta_s",
    "delta_l": "delta_l",
    "x01": "x01",
    "x02": "x02",
    "x0inf": "x0inf",
    "f1": "f1",
    "f2": "f2",
    "ic50": "ic50",
}
_WORKER_CONTEXT = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index_start", type=int)
    parser.add_argument("index_end", type=int)
    parser.add_argument("model", help="fixed parameter set name from stochastic_model/parameters.py")
    parser.add_argument("run", help="input sample filename stem")
    parser.add_argument("--final_run", action="store_true", help="save full event logs instead of ABC distances")
    parser.add_argument("--population", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--input", type=Path, help="sample CSV; defaults to inputs/<model>/<run>.csv")
    parser.add_argument("--output", type=Path, help="output directory; defaults to results/<model>/<run>/")
    parser.add_argument("--workers", type=int, default=1, help="independent samples to run concurrently")
    return parser.parse_args(argv)


def load_population(path):
    population = pd.read_csv(path)
    required = {
        "SEX_PARTNERS_MALE_ANAL_UNCODED",
        "lambda_plus",
        "lambda_minus",
    }
    missing = required.difference(population.columns)
    if missing:
        raise ValueError(f"population file is missing required columns: {', '.join(sorted(missing))}")

    if "MPX_VERHALTEN_REDUCED" in population:
        reduced = population["MPX_VERHALTEN_REDUCED"].to_numpy(dtype=bool)
    else:
        reduced = np.zeros(len(population), dtype=bool)
        for column in ("MPX_VERHALTEN_STRONGLY_REDUCED", "MPX_VERHALTEN_SOMEWHAT_REDUCED"):
            if column in population:
                reduced |= population[column].fillna(0).to_numpy(dtype=bool)

    return (
        population["SEX_PARTNERS_MALE_ANAL_UNCODED"].to_numpy(dtype=int),
        population["lambda_plus"].to_numpy(dtype=float),
        population["lambda_minus"].to_numpy(dtype=float),
        reduced,
    )


def diagnosis_distances(result_df, observed, horizon, successful=True, diagnosis_times=None):
    """Return weekly and cumulative Euclidean diagnosis-count distances."""
    if not successful:
        return 1e6, 1e6
    diagnosed = (
        np.asarray(diagnosis_times, dtype=float)
        if diagnosis_times is not None
        else np.fromiter(
            (row[0] for row in result_df if row[1] == 8 or row[1] == 12),
            dtype=float,
        )
    )
    simulated, _ = np.histogram(diagnosed, bins=np.arange(0, horizon + 1))
    observed = np.asarray(observed, dtype=float)
    if len(simulated) != len(observed):
        raise ValueError("observed cases must have one count per simulation week")
    return (
        float(np.linalg.norm(observed - simulated)),
        float(np.linalg.norm(np.cumsum(observed) - np.cumsum(simulated))),
    )


def _parameters_for_row(fixed, row):
    parameters = dict(fixed)
    for column, key in PARAMETER_COLUMNS.items():
        if column in row and pd.notna(row[column]):
            value = row[column]
            parameters[key] = int(value) if key == "I0" else float(value)
    return parameters


def _initialize_worker(context):
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = dict(context)
    _WORKER_CONTEXT["simulator"] = None


def _run_sample(task):
    index, sample = task
    print(index)
    started = time.perf_counter()
    context = _WORKER_CONTEXT
    fixed_parameters = context["fixed_parameters"]
    degrees = context["degrees"]
    lambda_plus = context["lambda_plus"]
    lambda_minus = context["lambda_minus"]
    behaviour_reduced = context["behaviour_reduced"]
    vacc1_t = context["vacc1_t"]
    vacc2_t = context["vacc2_t"]
    imports_t = context["imports_t"]
    observed = context["observed"]
    horizon = context["horizon"]
    output_directory = context["output_directory"]
    final_run = context["final_run"]

    seed = int(sample["seed"])
    parameters = _parameters_for_row(fixed_parameters, sample)
    simulator = context["simulator"]
    if simulator is None:
        simulator = HASMeanFieldSimulator(
            degrees=degrees,
            lambda_plus=lambda_plus,
            lambda_minus=lambda_minus,
            parameters=parameters,
            behaviour_reduced=behaviour_reduced,
            vacc1_t=vacc1_t,
            vacc2_t=vacc2_t,
            rng=np.random.default_rng(seed),
            record_events=final_run,
        )
        context["simulator"] = simulator
    else:
        simulator.reset(
            parameters=parameters,
            rng=np.random.default_rng(seed),
            record_events=final_run,
        )
    simulator.initialize_reaction_dict(diag=float(sample["diag"]))
    simulator.initialize_imports(imports_t)

    simulator.simulate(beta=float(sample["beta"]), diag=float(sample["diag"]), T=horizon)
    elapsed = time.perf_counter() - started

    if final_run:
        pd.DataFrame(
            simulator.result_df,
            columns=["time", "event", "degree", "inf_id"],
        ).to_csv(output_directory / f"result_{index}.csv", index=False)
        return index, None, None, elapsed

    distance, distance_cum = diagnosis_distances(
        simulator.result_df,
        observed,
        horizon,
        simulator.successful_finished,
        diagnosis_times=simulator.diagnosis_times,
    )
    return index, distance, distance_cum, elapsed


def main(argv=None):
    args = parse_args(argv)
    if args.index_start < 0 or args.index_end < args.index_start:
        raise ValueError("require 0 <= index_start <= index_end")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.model not in parameter_sets:
        raise ValueError(f"unknown model {args.model!r}; available: {', '.join(sorted(parameter_sets))}")

    population_path = args.population or REPO_ROOT / "data" / "mpox_2022_paper" / "population2.csv"
    cases_path = args.cases or REPO_ROOT / "data" / "berlin_mpox_all.csv"
    input_path = args.input or REPO_ROOT / "inputs" / args.model / f"{args.run}.csv"
    output_directory = args.output or REPO_ROOT / "results" / args.model / args.run
    output_directory.mkdir(parents=True, exist_ok=True)

    # Disease/immunity defaults come from the mean-field 2022 parameter set;
    # the requested model set then overrides its outbreak-specific settings.
    fixed_parameters = dict(parameter_sets["model2022"])
    fixed_parameters.update(parameter_sets[args.model])
    degrees, lambda_plus, lambda_minus, behaviour_reduced = load_population(population_path)
    if len(degrees) == 0:
        raise ValueError("population file contains no agents")

    all_cases = pd.read_csv(cases_path)
    required_case_columns = {"start_date_week", "reported_cases", "first_dosis", "second_dosis"}
    if fixed_parameters.get("imports", False):
        required_case_columns.add("imports_reported")
    missing = required_case_columns.difference(all_cases.columns)
    if missing:
        raise ValueError(f"case file is missing required columns: {', '.join(sorted(missing))}")

    all_cases = all_cases[all_cases["start_date_week"] <= fixed_parameters["end_date"]].reset_index(drop=True)
    observed = all_cases["reported_cases"].to_numpy(dtype=int)
    horizon = len(observed)
    if horizon == 0:
        raise ValueError("no case weeks remain after applying the model end_date")
    vacc1_t = all_cases["first_dosis"].to_numpy(dtype=int)
    vacc2_t = all_cases["second_dosis"].to_numpy(dtype=int)
    imports_t = (
        all_cases["imports_reported"].to_numpy(dtype=int)
        if fixed_parameters.get("imports", False)
        else np.zeros(horizon, dtype=int)
    )

    samples = pd.read_csv(input_path)
    if args.index_end > len(samples):
        raise ValueError(f"index_end {args.index_end} exceeds sample count {len(samples)}")
    for required in ("beta", "diag", "seed"):
        if required not in samples:
            raise ValueError(f"sample file is missing required column {required!r}")

    context = {
        "fixed_parameters": fixed_parameters,
        "degrees": degrees,
        "lambda_plus": lambda_plus,
        "lambda_minus": lambda_minus,
        "behaviour_reduced": behaviour_reduced,
        "vacc1_t": vacc1_t,
        "vacc2_t": vacc2_t,
        "imports_t": imports_t,
        "observed": observed,
        "horizon": horizon,
        "output_directory": output_directory,
        "final_run": args.final_run,
    }
    tasks = (
        (index, samples.iloc[index].to_dict())
        for index in range(args.index_start, args.index_end)
    )
    _initialize_worker(context)
    if args.workers == 1:
        sample_results = list(map(_run_sample, tasks))
        #for index, distance, distance_cum, elapsed in sample_results:
        #    print(f"Sample {index}: simulated in {elapsed:.2f}s")
        #    if not args.final_run:
        #        print(f"Sample {index}: distance={distance:.6g}, cumulative={distance_cum:.6g}")
    else:
        mp_context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp_context,
            initializer=_initialize_worker,
            initargs=(context,),
        ) as executor:
            sample_results = list(executor.map(_run_sample, tasks))
        for index, distance, distance_cum, elapsed in sample_results:
            print(f"Sample {index}: simulated in {elapsed:.2f}s")
            if not args.final_run:
                print(f"Sample {index}: distance={distance:.6g}, cumulative={distance_cum:.6g}")

    if not args.final_run:
        distance_rows = [
            [index, distance, distance_cum]
            for index, distance, distance_cum, _ in sample_results
        ]
        output_path = output_directory / f"result_{args.index_start}_{args.index_end}.csv"
        pd.DataFrame(distance_rows, columns=["index", "distance", "distance_cum"]).to_csv(
            output_path, index=False
        )
        print(f"Saved distances to {output_path}")

    current, peak = tracemalloc.get_traced_memory()
    print(f"Current memory usage is {current / 10**6}MB; Peak was {peak / 10**6}MB")
    tracemalloc.stop()


if __name__ == "__main__":
    main()


