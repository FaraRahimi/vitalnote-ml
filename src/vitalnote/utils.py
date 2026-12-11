from pathlib import Path
import pandas as pd

# Dataset dir is the parent of parent src/vitalnote/
DATASET_DIR = Path(__file__).parent.parent.parent / "dataset"
WORKSPACE_DIR = Path(__file__).parent.parent.parent / "workspace"


def read_dataset(dataset: str, **kwargs) -> pd.DataFrame:
    """
    Read pandas dataset from folder
    """
    return pd.read_csv(DATASET_DIR / f"{dataset}.csv.gz", compression="gzip", **kwargs)
