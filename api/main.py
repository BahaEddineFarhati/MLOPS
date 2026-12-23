import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import AliasChoices, BaseModel, ConfigDict, Field


FEATURE_NAMES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280/od315_of_diluted_wines",
    "proline",
]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api-vins")


class VinRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    alcohol: float
    malic_acid: float
    ash: float
    alcalinity_of_ash: float
    magnesium: float
    total_phenols: float
    flavanoids: float
    nonflavanoid_phenols: float
    proanthocyanins: float
    color_intensity: float
    hue: float
    od280_od315_of_diluted_wines: float = Field(
        validation_alias=AliasChoices(
            "od280_od315_of_diluted_wines",
            "od280/od315_of_diluted_wines",
        )
    )
    proline: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path("modeles/modele_final.pkl")
    app.state.model = joblib.load(model_path)
    logger.info("Modele charge depuis %s", model_path)
    yield
    app.state.model = None


app = FastAPI(
    title="API de classification des vins",
    version="1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(vin: VinRequest):
    attributes = {name: getattr(vin, name) for name in FEATURE_NAMES if name != "od280/od315_of_diluted_wines"}
    attributes["od280/od315_of_diluted_wines"] = vin.od280_od315_of_diluted_wines
    values = pd.DataFrame([[attributes[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)
    prediction = int(app.state.model.predict(values)[0])
    probabilities = app.state.model.predict_proba(values)[0]
    confidence = float(max(probabilities))
    logger.info("Prediction=%s confiance=%.6f entrees=%s", prediction, confidence, vin.model_dump())
    return {
        "classe": prediction,
        "confiance": round(confidence, 6),
        "version_modele": "1.0",
    }
