"""Compatibility entry point for the beta/diag grid fitter."""

if __package__:
    from .fit_beta_diag import main
else:
    from fit_beta_diag import main


if __name__ == "__main__":
    main()
