import sys
from pathlib import Path

import pandas as pd


def valider(path: str) -> bool:
    data = pd.read_csv(path)
    errors = []

    if len(data.columns) != 14:
        errors.append(f"Le fichier doit contenir 14 colonnes, trouve: {len(data.columns)}")
    if len(data) < 150:
        errors.append(f"Il faut au moins 150 lignes, trouve: {len(data)}")

    missing_ratio = data.isna().mean() * 100
    for column, ratio in missing_ratio.items():
        if ratio > 5:
            errors.append(
                f"{column}: {ratio:.2f}% de valeurs manquantes (maximum autorise: 5%)"
            )

    if "classe" in data.columns:
        invalid_classes = set(data["classe"].dropna().unique()) - {0, 1, 2}
        if invalid_classes:
            errors.append(f"Classes interdites trouvees: {sorted(invalid_classes)}")

    for column in data.columns:
        if column != "classe" and pd.api.types.is_numeric_dtype(data[column]):
            negative_count = int((data[column].dropna() < 0).sum())
            if negative_count:
                errors.append(f"{column}: {negative_count} valeur(s) negative(s)")

    if errors:
        print(f"ECHEC DE VALIDATION: {path}")
        for error in errors:
            print(f"- {error}")
        return False

    print(f"VALIDATION OK: {path} ({len(data)} lignes, {len(data.columns)} colonnes)")
    return True


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else "data/vins.csv"
    if not Path(source).is_file():
        print(f"Fichier introuvable: {source}")
        raise SystemExit(1)
    raise SystemExit(0 if valider(source) else 1)
