"""Evaluate beta/diag samples over the full timeline with post-cutoff hypotheses."""

import sys

import numpy as np
import pandas as pd

if __package__:
    from . import runner
    from .common import CODE_ROOT
else:
    import runner
    from common import CODE_ROOT


DEFAULT_PARAMETER_CHANGE_DATE = "2022-10-31"


def _validate_samples(samples):
    missing = {"beta", "diag", "seed"}.difference(samples.columns)
    if missing:
        raise ValueError(
            f"sample file is missing required columns: {', '.join(sorted(missing))}"
        )
    if "gamma" in samples.columns:
        raise ValueError(
            "gamma is fixed from scale_I; calibration samples must use beta, diag, "
            "and seed"
        )
    numeric_columns = [
        column for column in (
            "beta", "diag", "seed", "beta2", "diag2", "diag_factor",
            "diag_2nd_factor", "dpsi", "infectiousness_2nd_factor",
            "long_mpox_prob", "seed2",
        )
        if column in samples.columns
    ]
    values = samples[numeric_columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values[["beta", "diag", "seed"]].to_numpy(dtype=float)).all():
        raise ValueError("beta, diag, and seed values must be finite")
    if np.any(values["beta"] < 0.0) or np.any(values["diag"] < 0.0):
        raise ValueError("beta and diag must be non-negative")
    for name in ("seed", "seed2"):
        if name in values:
            seeds = values[name].dropna().to_numpy(dtype=float)
            if np.any(seeds < 0.0) or np.any(seeds != np.floor(seeds)):
                raise ValueError(f"{name} values must be non-negative integers")
    for name in ("beta2",):
        if name in values and np.any(values[name].dropna() < 0.0):
            raise ValueError(f"{name} values must be non-negative")
    for name in ("diag2",):
        if name in values and np.any(values[name].dropna() < 0.0):
            raise ValueError(f"{name} values must be non-negative")
    if "dpsi" in values and np.any(values["dpsi"].dropna() <= 0.0):
        raise ValueError("dpsi values must be positive")
    if "long_mpox_prob" in values and np.any(
        (values["long_mpox_prob"].dropna() < 0.0)
        | (values["long_mpox_prob"].dropna() > 1.0)
    ):
        raise ValueError("long_mpox_prob values must be between 0 and 1")
    if "diag_2nd_factor" in values and np.any(
        values["diag_2nd_factor"].dropna() <= 0.0
    ):
        raise ValueError("diag_2nd_factor values must be positive")


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = runner.parse_args(
        arguments, description=__doc__, allow_final_run=False
    )
    input_path = args.input or CODE_ROOT / "inputs" / args.model / f"{args.run}.csv"
    samples = pd.read_csv(input_path)
    _validate_samples(samples)

    if args.case_cutoff is None:
        cases_path = args.cases or CODE_ROOT / "data" / "berlin_mpox_all.csv"
        case_dates = pd.to_datetime(
            pd.read_csv(cases_path, usecols=["start_date_week"])["start_date_week"],
            errors="raise",
        )
        arguments.extend(["--case-cutoff", case_dates.max().date().isoformat()])
    if args.parameter_change_date is None:
        arguments.extend(["--parameter-change-date", DEFAULT_PARAMETER_CHANGE_DATE])
    if args.output is None:
        output_path = (
            CODE_ROOT / "results" / "explicit_network"
            / args.model / f"{args.run}_full_timeline"
        )
        arguments.extend(["--output", str(output_path)])
    arguments.append("--full-timeline")
    return runner.main(arguments)


if __name__ == "__main__":
    main()
