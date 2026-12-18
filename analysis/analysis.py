"""Analysis module for DataScout.

Responsibilities (to be implemented in Phase 3):
    - Load firm data from `data/` using pandas.
    - Clean, validate, and transform the dataset.
    - Compute summary statistics and rankings.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def load_data(filepath):
    """Load a CSV file from the data directory into a DataFrame.

    Args:
        filepath: Path to the CSV file (absolute or relative to DATA_DIR).

    Returns:
        pandas.DataFrame with the loaded data.
    """
    path = Path(filepath)
    if not path.is_absolute():
        path = DATA_DIR / path
    return pd.read_csv(path)


def analyze_data():
    """Placeholder for the main analysis routine.

    TODO (Phase 3): implement cleaning and analysis logic.
    """
    raise NotImplementedError("Analysis is implemented in Phase 3.")
