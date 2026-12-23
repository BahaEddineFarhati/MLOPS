from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine


def main() -> None:
    wine = load_wine(as_frame=True)
    features = wine.data.copy()
    rng = np.random.default_rng(42)

    normal = features.sample(n=120, random_state=42).reset_index(drop=True)
    derived = features.sample(n=120, random_state=43).reset_index(drop=True)
    derived["alcohol"] = derived["alcohol"] + 1.2
    derived["color_intensity"] = derived["color_intensity"] * 1.5
    derived["proline"] = derived["proline"] + rng.normal(0, 30, size=len(derived))

    output = Path("data")
    output.mkdir(parents=True, exist_ok=True)
    normal.to_csv(output / "production_normale.csv", index=False)
    derived.to_csv(output / "production_derive.csv", index=False)
    print("Lots generees: data/production_normale.csv et data/production_derive.csv")


if __name__ == "__main__":
    main()
