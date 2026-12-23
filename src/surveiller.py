import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 2:
        return 0.0

    expected_counts, _ = np.histogram(expected, bins=edges)
    actual_counts, _ = np.histogram(actual, bins=edges)
    expected_pct = np.clip(expected_counts / max(expected_counts.sum(), 1), 0.0001, None)
    actual_pct = np.clip(actual_counts / max(actual_counts.sum(), 1), 0.0001, None)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def main(source: str) -> int:
    reference = pd.read_csv("data/vins.csv").drop(columns=["classe"])
    production = pd.read_csv(source)
    rows = []
    drift_detected = False

    for column in reference.columns:
        if column not in production.columns:
            rows.append(
                {"caracteristique": column, "PSI": None, "KS_stat": None,
                 "p_value": None, "derive": "ERREUR: colonne absente"}
            )
            drift_detected = True
            continue

        expected = reference[column].dropna().to_numpy(dtype=float)
        actual = production[column].dropna().to_numpy(dtype=float)
        psi_value = psi(expected, actual)
        ks_stat, p_value = ks_2samp(expected, actual)
        drift = bool(psi_value > 0.25 or p_value < 0.01)
        drift_detected = drift_detected or drift
        rows.append(
            {
                "caracteristique": column,
                "PSI": round(psi_value, 6),
                "KS_stat": round(float(ks_stat), 6),
                "p_value": round(float(p_value), 6),
                "derive": "OUI" if drift else "NON",
            }
        )

    print(
        pd.DataFrame(rows).to_string(
            index=False,
            columns=["caracteristique", "PSI", "KS_stat", "p_value", "derive"],
        )
    )

    stem = Path(source).stem
    report_name = "rapport_normal.json" if "normale" in stem else "rapport_derive.json"
    report = {"source": source, "derive_detectee": drift_detected, "colonnes": rows}
    Path("data").mkdir(parents=True, exist_ok=True)
    Path("data", report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")

    if drift_detected:
        print("ALERTE: derive detectee dans au moins une caracteristique.")
        return 2
    print("OK: aucune derive significative detectee.")
    return 0


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else "data/production_normale.csv"
    raise SystemExit(main(source))
