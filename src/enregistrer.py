import json
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient


def main() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    with open("modeles/run_id.txt", encoding="utf-8") as stream:
        run_id = stream.read().strip()
    with open("metriques.json", encoding="utf-8") as stream:
        metrics = json.load(stream)

    source = f"runs:/{{0}}/modele".format(run_id)
    registered = mlflow.register_model(source, "classifieur-vins")
    client = MlflowClient()
    client.set_registered_model_alias("classifieur-vins", "champion", registered.version)
    client.update_model_version(
        name="classifieur-vins",
        version=registered.version,
        description=(
            "Meilleur classifieur Wine: "
            f"n_estimators={metrics['n_estimators']}, "
            f"max_depth={metrics['max_depth']}, "
            f"cv_mean={metrics['cv_mean']:.6f}"
        ),
    )

    reloaded = mlflow.pyfunc.load_model("models:/classifieur-vins@champion")
    print(
        f"Modele enregistre: classifieur-vins v{registered.version}, "
        f"alias champion, run={run_id}"
    )
    print(f"Rechargement teste: {type(reloaded).__name__}")


if __name__ == "__main__":
    main()
