"""Composable scikit-learn pipelines for numeric amounts and monthly status codes."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.data import BILLS, PAYMENTS, STATUSES
from credit_risk.features import DERIVED, RepaymentFeatures


def build_pipeline(family, *, enriched=True, estimator=None):
    """Return a fresh pipeline. Fit the entire object inside each training fold."""
    if family not in ("linear", "tree"):
        raise ValueError("Expected linear or tree")
    amounts = ["LIMIT_BAL", *BILLS, *PAYMENTS]
    numeric = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if family == "linear":
        numeric.append(("scale", StandardScaler()))
    statuses = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        [
            ("numeric", Pipeline(numeric), amounts + (DERIVED if enriched else [])),
            ("status", statuses, STATUSES),
        ]
    )
    steps = [("features", RepaymentFeatures(enriched)), ("columns", columns)]
    if estimator is not None:
        steps.append(("model", estimator))
    return Pipeline(steps)
