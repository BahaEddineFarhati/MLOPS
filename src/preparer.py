from pathlib import Path

import pandas as pd
from sklearn.datasets import load_wine


def preparer() -> Path:
    wine = load_wine(as_frame=True)
    data = wine.frame.copy()
    data = data.rename(columns={"target": "classe"})

    output = Path("data/vins.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output, index=False)
    print(
        f"Dataset Wine genere : {data.shape[0]} lignes, "
        f"{data.shape[1]} colonnes, classes={sorted(data['classe'].unique().tolist())}"
    )
    return output


if __name__ == "__main__":
    preparer()
