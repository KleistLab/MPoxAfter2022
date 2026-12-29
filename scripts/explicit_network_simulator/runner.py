"""Run existing HAS parameter samples through the explicit-network engine."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

if __package__:
    from . import simulate
    from .common import (
        CODE_ROOT,
        TRAJECTORY_COLUMNS,
        engine_parameters,
        load_simulation_inputs,
        parameter_sets,
    )
else:
    from _engine import simulate
    from common import (
        CODE_ROOT,
        TRAJECTORY_COLUMNS,
        engine_parameters,
        load_simulation_inputs,
        parameter_sets,
    )


_WORKER_CONTEXT = None


def parse_args(argv=None, *, description=None, allow_final_run=True):
    parser = argparse.ArgumentParser(description=description or __doc__)
    parser.add_argument("index_start", type=int)
    parser.add_argument("index_end", type=int, help="exclusive sample index")
    parser.add_argument("model", help="fixed parameter set from stochastic_model/parameters.py")
    parser.add_argument("run", help="sample CSV filename stem")
    if allow_final_run:
        parser.add_argument("--final_run", "--final-run", action="store_true")
    parser.add_argument("--population", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--input", type=Path, help="sample CSV path")
    parser.add_argument("--output", type=Path, help="output directory")
    parser.add_argument(
        "--case-cutoff",
        "--training-end-date",
        dest="case_cutoff",
        help="last included observation date (default: selected model end_date)",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--diagnosis-rate", type=float, default=0.1036)
    parser.add_argument("--record-network-events", action="store_true")
    parser.add_argument("--full-timeline", action="store_true")
    parser.add_argument("--parameter-change-date")
    return parser.parse_args(argv)


def _initialize_worker(context):
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context


def _run_sample(task):
    index, sample = task
    context = _WORKER_CONTEXT
    started = time.perf_counter()
    fixed = context["fixed_parameters"]

    sample_parameters = dict(fixed)
    post_sample_parameters = {}
    for column, key in context["parameter_columns"].items():
        if column in sample and pd.notna(sample[column]):
            value = sample[column]
            if context.get("full_timeline") and column in {
                "dpsi",
                "diag_2nd_factor",
                "infectiousness_2nd_factor",
                "long_mpox_prob",
            }:
                post_sample_parameters[key] = float(value)
            else:
                sample_parameters[key] = int(value) if key == "I0" else float(value)

    if context.get("full_timeline"):
        for key in ("dpsi", "infectiousness_2nd_factor", "long_mpox_prob"):
            if key in context["pre_timeline_parameters"]:
                sample_parameters[key] = context["pre_timeline_parameters"][key]

    gamma = sample.get("gamma")
    if gamma is None or pd.isna(gamma):
        scale_i = float(sample_parameters["scale_I"])
        if scale_i <= 0.0:
            raise ValueError(f"sample {index} has non-positive scale_I")
        gamma = 1.0 / (5.0 * scale_i)
    diagnosis_rate = sample.get("diag")
    if diagnosis_rate is None or pd.isna(diagnosis_rate):
        diagnosis_rate = context["diagnosis_rate"] * float(
            sample_parameters.get("diag_factor", 1.0)
        )
    seed = int(sample["seed"])
    beta = float(sample["beta"])

    parameters = engine_parameters(
        sample_parameters,
        record_events=context["final_run"],
        record_transmissions=context["final_run"],
        record_network_events=(
            context["final_run"] and context["record_network_events"]
        ),
    )
    if context.get("full_timeline"):
        post_fixed = context["post_timeline_parameters"]
        post_beta = sample.get("beta2")
        if post_beta is None or pd.isna(post_beta):
            post_beta = beta
        post_diagnosis_rate = sample.get("diag2")
        if post_diagnosis_rate is None or pd.isna(post_diagnosis_rate):
            diag_factor = sample.get("diag_factor")
            post_diagnosis_rate = (
                diagnosis_rate * float(diag_factor)
                if diag_factor is not None and pd.notna(diag_factor)
                else diagnosis_rate
            )
        post_diagnosis_rate = float(post_diagnosis_rate)
        post_diag_2nd_factor = post_sample_parameters.get(
            "diag_2nd_factor", post_fixed.get("diag_2nd_factor", 1.0)
        )
        parameters.update({
            "parameter_change_time": context["parameter_change_time"],
            "post_beta": float(post_beta),
            "post_diagnosis_rate": post_diagnosis_rate,
            "post_dpsi": float(post_sample_parameters.get(
                "dpsi", post_fixed.get("dpsi", 1.0)
            )),
            "post_infectiousness_2nd_factor": float(post_sample_parameters.get(
                "infectiousness_2nd_factor",
                post_fixed.get("infectiousness_2nd_factor", 1.0),
            )),
            "post_long_mpox_prob": float(post_sample_parameters.get(
                "long_mpox_prob", post_fixed.get("long_mpox_prob", 0.0)
            )),
            "post_diag_2nd_factor": float(post_diag_2nd_factor),
        })
        if "seed2" in sample and pd.notna(sample["seed2"]):
            parameters["post_seed"] = int(sample["seed2"])
    first_doses = context["vaccination_first"]
    second_doses = context["vaccination_second"]
    result = simulate(
        context["degrees"].tolist(),
        context["lambda_plus"].tolist(),
        context["lambda_minus"].tolist(),
        context["behaviour_reduced"].tolist(),
        first_doses.tolist(),
        second_doses.tolist(),
        context["imports"].tolist(),
        parameters,
        beta,
        float(gamma),
        float(diagnosis_rate),
        float(context["horizon"]),
        seed,
        context["seed_degrees"].tolist(),
    )

    if context["final_run"]:
        output = context["output_directory"]
        event_log = pd.DataFrame(result["events"], columns=[
            "time", "event", "agent", "source", "degree", "infection_id"
        ])
        event_log.to_csv(output / f"events_{index}.csv", index=False)
        event_log.rename(columns={"infection_id": "inf_id"})[
            ["time", "event", "degree", "inf_id"]
        ].to_csv(output / f"result_{index}.csv", index=False)
        pd.DataFrame(result["transmissions"], columns=[
            "time", "source", "target", "infection_id"
        ]).to_csv(output / f"transmissions_{index}.csv", index=False)
        pd.DataFrame(
            result["trajectory"], columns=TRAJECTORY_COLUMNS
        ).to_csv(output / f"trajectory_{index}.csv", index=False)
        if context["record_network_events"]:
            pd.DataFrame(
                result["network_events"],
                columns=["time", "event", "first", "second"],
            ).to_csv(output / f"network_events_{index}.csv", index=False)
        outcome = (index, None, None)
    else:
        cumulative = np.asarray(result["trajectory"], dtype=float)[:, 8]
        simulated = np.diff(cumulative)
        observed = context["observed"]
        outcome = (
            index,
            float(np.linalg.norm(observed - simulated)),
            float(np.linalg.norm(np.cumsum(observed) - np.cumsum(simulated))),
        )
    return (*outcome, time.perf_counter() - started)


def main(argv=None):
    args = parse_args(argv)
    if args.index_start < 0 or args.index_end < args.index_start:
        raise ValueError("require 0 <= index_start <= index_end")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.diagnosis_rate < 0.0:
        raise ValueError("--diagnosis-rate must be non-negative")
    if args.full_timeline and not args.parameter_change_date:
        raise ValueError("--parameter-change-date is required with --full-timeline")

    input_path = args.input or CODE_ROOT / "inputs" / args.model / f"{args.run}.csv"
    output_directory = args.output or CODE_ROOT / "results" / "explicit_network" / args.model / args.run
    output_directory.mkdir(parents=True, exist_ok=True)
    inputs = load_simulation_inputs(
        args.model, args.population, args.cases, case_cutoff=args.case_cutoff
    )
    if args.full_timeline:
        parameter_change_date = pd.Timestamp(args.parameter_change_date).normalize()
        dates = pd.to_datetime(inputs["cases"]["start_date_week"], errors="raise")
        parameter_change_time = int((dates <= parameter_change_date).sum())
        if parameter_change_time <= 0 or parameter_change_time >= len(inputs["cases"]):
            raise ValueError(
                "parameter-change date must leave at least one observation week "
                "before and after the change"
            )
        pre_timeline_parameters = dict(inputs["fixed_parameters"])
        for key in ("dpsi", "infectiousness_2nd_factor", "long_mpox_prob"):
            if key in parameter_sets["model2022"]:
                pre_timeline_parameters[key] = parameter_sets["model2022"][key]
        post_timeline_parameters = dict(inputs["fixed_parameters"])
    else:
        parameter_change_time = None
        pre_timeline_parameters = {}
        post_timeline_parameters = {}

    samples = pd.read_csv(input_path)
    for required in ("beta", "seed"):
        if required not in samples:
            raise ValueError(f"sample file is missing required column {required!r}")
    if args.index_end > len(samples):
        raise ValueError(
            f"index_end {args.index_end} exceeds sample count {len(samples)}"
        )
    if args.index_start == args.index_end:
        raise ValueError("sample index range is empty")

    parameter_columns = {
        "i0": "I0",
        "I0": "I0",
        "scale_E": "scale_E",
        "scale_I": "scale_I",
        "dpsi": "dpsi",
        "diag_2nd_factor": "diag_2nd_factor",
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
    context = {
        **inputs,
        "output_directory": output_directory,
        "final_run": args.final_run,
        "record_network_events": args.record_network_events,
        "diagnosis_rate": args.diagnosis_rate,
        "parameter_columns": parameter_columns,
        "full_timeline": args.full_timeline,
        "parameter_change_time": parameter_change_time,
        "pre_timeline_parameters": pre_timeline_parameters,
        "post_timeline_parameters": post_timeline_parameters,
    }
    tasks = (
        (index, samples.iloc[index].to_dict())
        for index in range(args.index_start, args.index_end)
    )
    sample_count = args.index_end - args.index_start
    sample_results = []

    def report_progress(completed, result):
        index, distance, distance_cum, elapsed = result
        message = (
            f"Completed {completed}/{sample_count} parameter samples "
            f"(sample {index}) in {elapsed:.2f}s"
        )
        if not args.final_run:
            message += (
                f"; weekly distance={distance:.6g}, "
                f"cumulative={distance_cum:.6g}"
            )
        print(message, flush=True)

    if args.workers == 1:
        _initialize_worker(context)
        for completed, task in enumerate(tasks, start=1):
            result = _run_sample(task)
            sample_results.append(result)
            report_progress(completed, result)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(context,),
        ) as executor:
            task_iterator = iter(tasks)
            pending = set()
            for _ in range(min(args.workers, sample_count)):
                pending.add(executor.submit(_run_sample, next(task_iterator)))
            completed = 0
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    result = future.result()
                    sample_results.append(result)
                    completed += 1
                    report_progress(completed, result)
                    try:
                        task = next(task_iterator)
                    except StopIteration:
                        continue
                    pending.add(executor.submit(_run_sample, task))

    sample_results.sort(key=lambda result: result[0])

    if not args.final_run:
        output_path = output_directory / f"result_{args.index_start}_{args.index_end}.csv"
        pd.DataFrame(
            sample_results,
            columns=["index", "distance", "distance_cum", "elapsed_seconds"],
        ).drop(columns="elapsed_seconds").to_csv(output_path, index=False)
        print(f"Saved distances to {output_path}")


if __name__ == "__main__":
    main()
