import json
import sys


def main() -> int:
    with open("metriques.json", encoding="utf-8") as stream:
        new_metrics = json.load(stream)
    with open("metriques_champion.json", encoding="utf-8") as stream:
        champion = json.load(stream)

    new_cv = float(new_metrics["cv_mean"])
    champion_cv = float(champion["cv_mean"])
    accepted = new_cv >= 0.90 and new_cv >= champion_cv - 0.005

    print(f"Nouveau cv_mean: {new_cv:.6f}")
    print(f"Champion cv_mean: {champion_cv:.6f}")
    if new_cv < 0.90:
        print("REFUS: cv_mean du nouveau modele inferieur a 0.90")
    elif new_cv < champion_cv - 0.005:
        print("REFUS: nouveau modele inferieur au champion de plus de 0.005")
    else:
        print("ACCEPTATION: les deux controles de la porte de qualite sont valides")

    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
