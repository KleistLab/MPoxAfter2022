"""Run beta/diag/seed samples and calculate weekly and cumulative distances."""

import sys

import numpy as np
import pandas as pd

if __package__:
    from . import runner
    from .common import CODE_ROOT
else:
    import runner
    from common import CODE_ROOT


DEFAULT_TRAINING_END_DATE = "2022-10-31"


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = runner.parse_args(
        arguments, description=__doc__, allow_final_run=False
    )

    input_path = args.input or CODE_ROOT / "inputs" / args.model / f"{args.run}.csv"
    samples = pd.read_csv(input_path)
    missing = {"beta", "diag", "seed"}.difference(samples.columns)
    if missing:
        raise ValueError(
            f"sample file is missing required columns: {', '.join(sorted(missing))}"
        )
    if "gamma" in samples.columns:
        raise ValueError(
            "gamma is fixed from scale_I for this calibration; provide diagnosis "
            "rates in a 'diag' column instead of varying gamma"
        )
    values = samples[["beta", "diag", "seed"]].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("beta, diag, and seed values must be finite")
    if np.any(values[:, 0] < 0.0) or np.any(values[:, 1] < 0.0):
        raise ValueError("beta and diag must be non-negative")
    if np.any(values[:, 2] < 0.0) or np.any(values[:, 2] != np.floor(values[:, 2])):
        raise ValueError("seed values must be non-negative integers")

    if args.case_cutoff is None:
        arguments.extend(["--case-cutoff", DEFAULT_TRAINING_END_DATE])
    return runner.main(arguments)


if __name__ == "__main__":
    main()
