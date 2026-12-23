import hashlib
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
import joblib


DATA_PATH = Path("data/vins.csv")
MODEL_PATH = Path("modeles/modele_final.pkl")
RUN_ID_PATH = Path("modeles/run_id.txt")
METRICS_PATH = Path("metriques.json")
EXPERIMENT_NAME = "vins-classification"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    with open("params.yaml", encoding="utf-8") as stream:
        params = yaml.safe_load(stream)["entrainement"]

    data = pd.read_csv(DATA_PATH)
    X = data.drop(columns=["classe"])
    y = data["classe"]
    test_size = float(params["test_size"])
    seed = int(params["seed"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
    results = []
    data_md5 = md5(DATA_PATH)

    for n_estimators in params["n_estimators"]:
        for max_depth in params["max_depth"]:
            with mlflow.start_run(run_name=f"rf_{n_estimators}_{max_depth}") as run:
                model = RandomForestClassifier(
                    n_estimators=int(n_estimators),
                    max_depth=int(max_depth),
                    random_state=seed,
                )
                cv_scores = cross_val_score(model, X_train, y_train, cv=5)
                cv_mean = float(cv_scores.mean())

                model.fit(X_train, y_train)
                acc_train = float(accuracy_score(y_train, model.predict(X_train)))
                acc_test = float(accuracy_score(y_test, model.predict(X_test)))

                mlflow.log_params(
                    {
                        "n_estimators": int(n_estimators),
                        "max_depth": int(max_depth),
                        "seed": seed,
                    }
                )
                mlflow.set_tag("donnees_md5", data_md5)
                mlflow.log_metrics(
                    {"acc_train": acc_train, "acc_test": acc_test, "cv_mean": cv_mean}
                )
                mlflow.sklearn.log_model(
                    model,
                    "modele",
                    skops_trusted_types=["sklearn.tree._tree.Tree"],
                )

                results.append(
                    {
                        "run_id": run.info.run_id,
                        "n_estimators": int(n_estimators),
                        "max_depth": int(max_depth),
                        "acc_train": acc_train,
                        "acc_test": acc_test,
                        "cv_mean": cv_mean,
                        "cv_scores": cv_scores.tolist(),
                    }
                )

    best = min(
        results,
        key=lambda item: (
            -item["cv_mean"],
            item["n_estimators"],
            item["max_depth"],
        ),
    )
    best_model = RandomForestClassifier(
        n_estimators=best["n_estimators"],
        max_depth=best["max_depth"],
        random_state=seed,
    )
    best_model.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    RUN_ID_PATH.write_text(best["run_id"], encoding="utf-8")
    METRICS_PATH.write_text(
        json.dumps(
            {
                "n_estimators": best["n_estimators"],
                "max_depth": best["max_depth"],
                "acc_train": best["acc_train"],
                "acc_test": best["acc_test"],
                "cv_mean": best["cv_mean"],
                "run_id": best["run_id"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("9 configurations testees.")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
