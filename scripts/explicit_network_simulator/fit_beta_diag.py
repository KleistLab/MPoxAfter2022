"""Grid-fit beta and diagnosis rate to weekly reported cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import simulate
    from .common import (
        CODE_ROOT,
        TRAJECTORY_COLUMNS,
        engine_parameters,
        load_simulation_inputs,
    )
else:
    from _engine import simulate
    from common import (
        CODE_ROOT,
        TRAJECTORY_COLUMNS,
        engine_parameters,
        load_simulation_inputs,
    )


_WORKER_CONTEXT = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model1")
    parser.add_argument(
        "--training-end-date",
        default="2022-10-31",
        help="last included observation week (default: original stochastic_model cutoff)",
    )
    parser.add_argument("--population", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--beta-min", type=float, default=0.1)
    parser.add_argument("--beta-max", type=float, default=100.0)
    parser.add_argument("--diag-min", type=float, default=0.05)
    parser.add_argument("--diag-max", type=float, default=0.5)
    parser.add_argument("--grid-points", type=int, default=12)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=202504)
    parser.add_argument("--save-best-events", action="store_true")
    return parser.parse_args(argv)


def _initialize_worker(context):
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context


def _simulate_candidate(task):
    candidate_id, beta, diag, seed = task
    context = _WORKER_CONTEXT
    result = simulate(
        context["degrees"].tolist(),
        context["lambda_plus"].tolist(),
        context["lambda_minus"].tolist(),
        context["behaviour_reduced"].tolist(),
        context["vaccination_first"].tolist(),
        context["vaccination_second"].tolist(),
        context["imports"].tolist(),
        context["parameters"],
        beta,
        context["gamma_fixed"],
        diag,
        float(context["horizon"]),
        seed,
        context["seed_degrees"].tolist(),
    )
    trajectory = np.asarray(result["trajectory"], dtype=float)
    weekly = np.diff(trajectory[:, 8])
    return candidate_id, seed, weekly, trajectory


def _poisson_log_score(observed, expected):
    safe_expected = np.maximum(expected, 1e-12)
    return float(np.sum(
        observed * np.log(safe_expected) - safe_expected
        - np.fromiter((math.lgamma(int(value) + 1) for value in observed), dtype=float)
    ))


def _write_best_outputs(args, inputs, output_directory, beta, diag, seeds,
                        gamma_fixed, parameters):
    context = {
        **inputs,
        "parameters": parameters,
        "gamma_fixed": gamma_fixed,
    }
    _initialize_worker(context)
    task_results = [
        _simulate_candidate((-1, beta, diag, int(seed)))
        for seed in seeds
    ]
    weekly_cases = np.asarray([row[2] for row in task_results], dtype=float)
    trajectories = np.asarray([row[3] for row in task_results], dtype=float)
    weekly_mean = weekly_cases.mean(axis=0)
    weeks = np.arange(inputs["horizon"])
    trajectory_output = pd.DataFrame({
        "week": weeks,
        "observed_cases": inputs["observed"],
        "predicted_cases_mean": weekly_mean,
        "predicted_cases_lower_95": np.quantile(weekly_cases, 0.025, axis=0),
        "predicted_cases_upper_95": np.quantile(weekly_cases, 0.975, axis=0),
    })
    for column_index, name in enumerate(TRAJECTORY_COLUMNS[1:], start=1):
        values = trajectories[:, :, column_index]
        weekly_values = values[:, 1:]
        trajectory_output[f"{name}_mean"] = weekly_values.mean(axis=0)
        trajectory_output[f"{name}_lower_95"] = np.quantile(
            weekly_values, 0.025, axis=0
        )
        trajectory_output[f"{name}_upper_95"] = np.quantile(
            weekly_values, 0.975, axis=0
        )
    trajectory_output.to_csv(output_directory / "best_trajectory.csv", index=False)

    if args.save_best_events:
        seed = int(seeds[0])
        result = simulate(
            inputs["degrees"].tolist(),
            inputs["lambda_plus"].tolist(),
            inputs["lambda_minus"].tolist(),
            inputs["behaviour_reduced"].tolist(),
            inputs["vaccination_first"].tolist(),
            inputs["vaccination_second"].tolist(),
            inputs["imports"].tolist(),
            engine_parameters(
                parameters,
                record_events=True,
                record_transmissions=True,
            ),
            beta,
            gamma_fixed,
            diag,
            float(inputs["horizon"]),
            seed,
            inputs["seed_degrees"].tolist(),
        )
        pd.DataFrame(result["events"], columns=[
            "time", "event", "agent", "source", "degree", "infection_id"
        ]).to_csv(output_directory / "best_events.csv", index=False)
        pd.DataFrame(result["transmissions"], columns=[
            "time", "source", "target", "infection_id"
        ]).to_csv(output_directory / "best_transmissions.csv", index=False)


def main(argv=None):
    args = parse_args(argv)
    if args.beta_min < 0.0 or args.beta_max <= args.beta_min:
        raise ValueError("beta bounds must satisfy 0 <= beta-min < beta-max")
    if args.diag_min < 0.0 or args.diag_max <= args.diag_min:
        raise ValueError("diag bounds must satisfy 0 <= diag-min < diag-max")
    if args.grid_points < 2 or args.replicates < 1 or args.workers < 1:
        raise ValueError("grid-points must be >= 2; replicates and workers must be >= 1")

    output_directory = args.output or (
        CODE_ROOT
        / "results"
        / "explicit_network"
        / "fits"
        / f"{args.model}_beta_diag_through_{args.training_end_date}"
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    training_end_date = pd.Timestamp(args.training_end_date).date().isoformat()
    inputs = load_simulation_inputs(
        args.model,
        args.population,
        args.cases,
        case_cutoff=training_end_date,
    )
    fixed_parameters = inputs["fixed_parameters"]
    scale_i = float(fixed_parameters["scale_I"])
    if scale_i <= 0.0:
        raise ValueError("fixed scale_I must be positive")
    gamma_fixed = 1.0 / (5.0 * scale_i)
    parameters = engine_parameters(
        fixed_parameters,
        record_events=False,
        record_transmissions=False,
    )
    beta_values = np.linspace(args.beta_min, args.beta_max, args.grid_points)
    diag_values = np.linspace(args.diag_min, args.diag_max, args.grid_points)
    rng = np.random.default_rng(args.seed)
    seeds = rng.integers(0, np.iinfo(np.uint32).max, size=args.replicates, dtype=np.uint32)

    context = {
        **inputs,
        "parameters": parameters,
        "gamma_fixed": gamma_fixed,
    }
    tasks = []
    candidate_parameters = {}
    candidate_id = 0
    for beta in beta_values:
        for diag in diag_values:
            candidate_parameters[candidate_id] = (float(beta), float(diag))
            for seed in seeds:
                tasks.append((candidate_id, float(beta), float(diag), int(seed)))
            candidate_id += 1

    if args.workers == 1:
        _initialize_worker(context)
        simulation_results = list(map(_simulate_candidate, tasks))
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(context,),
        ) as executor:
            simulation_results = list(executor.map(_simulate_candidate, tasks))

    observed = inputs["observed"]
    rows = []
    for candidate_id, (beta, diag) in candidate_parameters.items():
        replicates = [
            row[2] for row in simulation_results if row[0] == candidate_id
        ]
        mean_cases = np.mean(replicates, axis=0)
        rows.append({
            "candidate_id": candidate_id,
            "beta": beta,
            "diag": diag,
            "gamma_fixed": gamma_fixed,
            "replicates": len(replicates),
            "poisson_log_score": _poisson_log_score(observed, mean_cases),
            "weekly_euclidean_distance": float(np.linalg.norm(observed - mean_cases)),
            "cumulative_euclidean_distance": float(
                np.linalg.norm(np.cumsum(observed) - np.cumsum(mean_cases))
            ),
        })
    grid = pd.DataFrame(rows).sort_values(
        ["poisson_log_score", "weekly_euclidean_distance"],
        ascending=[False, True],
    ).reset_index(drop=True)
    grid.insert(0, "rank", np.arange(1, len(grid) + 1))
    grid.to_csv(output_directory / "fit_grid.csv", index=False)
    best = grid.iloc[0]
    best_beta = float(best["beta"])
    best_diag = float(best["diag"])
    _write_best_outputs(
        args,
        inputs,
        output_directory,
        best_beta,
        best_diag,
        seeds,
        gamma_fixed,
        parameters,
    )
    with (output_directory / "best_parameters.json").open("w", encoding="utf-8") as file:
        json.dump({
            "model": args.model,
            "beta": best_beta,
            "diag": best_diag,
            "diag_units": "per week",
            "gamma_fixed_per_week": gamma_fixed,
            "infectious_period_mean_weeks": 1.0 / gamma_fixed,
            "training_end_date": training_end_date,
            "initial_seed_min_degree": parameters["initial_seed_min_degree"],
            "beta_bounds": [args.beta_min, args.beta_max],
            "diag_bounds": [args.diag_min, args.diag_max],
            "replicates": args.replicates,
            "grid_points_per_parameter": args.grid_points,
            "poisson_log_score": float(best["poisson_log_score"]),
            "seed": args.seed,
        }, file, indent=2)
        file.write("\n")
    print(
        f"Best grid candidate: beta={best_beta:.6g}, diag={best_diag:.6g}/week "
        f"(gamma fixed at {gamma_fixed:.6g}/week) "
        f"(Poisson log score {best['poisson_log_score']:.6g})"
    )
    print(f"Saved fit results to {output_directory}")


if __name__ == "__main__":
    main()
