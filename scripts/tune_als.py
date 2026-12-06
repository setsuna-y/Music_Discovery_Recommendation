"""Budgeted validation-only selection of ALS hyperparameters."""

from scripts.train_als import train


def main() -> None:
    """Fit the configured search budget and deploy the best validation model."""
    train(tune=True)


if __name__ == "__main__":
    main()
