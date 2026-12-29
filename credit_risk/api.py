"""Local inference for the frozen, sigmoid-calibrated forest."""

import hashlib
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from credit_risk.data import INPUTS

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "artifacts/policy/v1"
MANIFEST_HASH = "f8d46c03ca92da95abfcf0f13d5495029aa5b6efaa4d28ee99a7d1b0ce648770"
EXAMPLE = json.loads((ROOT / "examples/predict.json").read_bytes())
Status = Annotated[int, Field(ge=-2, le=9, description="Monthly status code. Positive means late.")]
Payment = Annotated[float, Field(ge=0, description="Payment in NT dollars.")]
Bill = Annotated[float, Field(description="Signed statement balance in NT dollars.")]


class History(BaseModel):
    """Six months, newest first. PAY_0 is September, PAY_2 is August."""

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, json_schema_extra={"examples": [EXAMPLE]}
    )
    LIMIT_BAL: float = Field(gt=0, description="Positive credit limit in NT dollars.")
    PAY_0: Status
    PAY_2: Status
    PAY_3: Status
    PAY_4: Status
    PAY_5: Status
    PAY_6: Status
    BILL_AMT1: Bill
    BILL_AMT2: Bill
    BILL_AMT3: Bill
    BILL_AMT4: Bill
    BILL_AMT5: Bill
    BILL_AMT6: Bill
    PAY_AMT1: Payment
    PAY_AMT2: Payment
    PAY_AMT3: Payment
    PAY_AMT4: Payment
    PAY_AMT5: Payment
    PAY_AMT6: Payment


class Prediction(BaseModel):
    probability_default: float = Field(ge=0, le=1)
    risk_flag: bool
    threshold: float = Field(ge=0, le=1)
    model_version: str


@dataclass(frozen=True)
class Scorer:
    model: object
    threshold: float
    model_version: str

    def predict(self, history: History) -> Prediction:
        frame = pd.DataFrame([history.model_dump()], columns=INPUTS)
        positive = list(self.model.classes_).index(1)
        p = float(self.model.predict_proba(frame)[0, positive])
        return Prediction(
            probability_default=p,
            risk_flag=p >= self.threshold,
            threshold=self.threshold,
            model_version=self.model_version,
        )


def verified_bytes(path, expected, *, source=False):
    data = path.read_bytes()
    if source:
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Release integrity check failed")
    return data


def load_release(folder=RELEASE):
    """Authenticate local release bytes before handing them to joblib."""
    meta = json.loads(verified_bytes(folder / "manifest.json", MANIFEST_HASH))
    verified_bytes(ROOT / "uv.lock", meta["lock_sha256"])
    for name in ("features.py", "preprocessing.py"):
        verified_bytes(ROOT / "credit_risk" / name, meta["code"][name], source=True)
    if any(version(k) != v for k, v in meta["packages"].items()):
        raise ValueError("Incompatible runtime")
    payload = verified_bytes(folder / "model.joblib", meta["model_sha256"])
    model = joblib.load(BytesIO(payload))
    if not (
        list(model.feature_names_in_) == meta["inputs"] == INPUTS == list(History.model_fields)
        and list(model.classes_) == [0, 1]
        and model.method == meta["calibration"] == "sigmoid"
        and meta["policy"]["policy"] == "threshold"
        and meta["rule"] == "p >= threshold"
    ):
        raise ValueError("Incompatible scoring contract")
    return Scorer(model, meta["policy"]["threshold"], meta["version"])


def create_app(loader=load_release):
    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.scorer = loader()
        except (
            OSError,
            ValueError,
            ImportError,
            AttributeError,
            KeyError,
            TypeError,
            RuntimeError,
        ):
            logging.getLogger(__name__).error("Verified model unavailable at startup")
            app.state.scorer = None
        yield
        app.state.scorer = None

    api = FastAPI(
        title="Credit Risk Scoring",
        version="1.0.0",
        lifespan=lifespan,
        description="Next-month default risk for existing cards. Educational use only. Use synthetic inputs.",
    )

    @api.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):
        # Never echo submitted values, extra keys or JSON fragments.
        fields = sorted(
            {loc[1] for err in exc.errors() if len(loc := err["loc"]) > 1 and loc[1] in INPUTS}
        )
        return JSONResponse(
            status_code=422, content={"detail": "Invalid financial history", "fields": fields}
        )

    def ready():
        if api.state.scorer is None:
            raise HTTPException(503, "Model unavailable")
        return api.state.scorer

    @api.get("/health", responses={503: {"description": "Model unavailable"}})
    def health():
        """Check model readiness without running a prediction."""
        return {"status": "ok", "model_version": ready().model_version}

    @api.post(
        "/predict",
        responses={
            503: {"description": "Model unavailable"},
            422: {"description": "Invalid financial history"},
            500: {"description": "Inference failed"},
        },
    )
    def predict(history: History) -> Prediction:
        """Flag a synthetic history when calibrated PD reaches the frozen threshold."""
        scorer = ready()
        try:
            return scorer.predict(history)
        except (ValueError, TypeError, ArithmeticError, RuntimeError, IndexError):
            raise HTTPException(500, "Inference failed") from None

    return api


app = create_app()
