"""Financial features computed independently for each cardholder."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from credit_risk.data import BILLS, INPUTS, PAYMENTS, STATUSES

DERIVED = [
    "credit_utilization",
    "average_credit_utilization",
    "max_payment_delay",
    "delayed_months",
    "total_payment",
    "average_bill",
    "balance_trend",
    "payment_to_bill",
    "payment_to_bill_missing",
    "recent_delay_change",
]


def _ordered(X):
    if not isinstance(X, pd.DataFrame) or not X.columns.is_unique or set(X.columns) != set(INPUTS):
        raise ValueError("Expected exactly the 19 unique financial input columns")
    data = X[INPUTS].astype(float)
    if np.isinf(data.to_numpy()).any():
        raise ValueError("Infinite input")
    return data


def _ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator > 0))


def _enrich(data):
    bills = data[BILLS]
    payments = data[PAYMENTS]
    codes = data[STATUSES]
    # Unknown codes remain categorical but cannot imply a duration.
    delays = codes.where(codes.isin(range(-2, 10))).clip(lower=0)
    late = delays.gt(0).astype(float).where(delays.notna())
    ratio = _ratio(payments.PAY_AMT1, bills.BILL_AMT2)
    result = data.assign(
        credit_utilization=_ratio(bills.BILL_AMT1.clip(lower=0), data.LIMIT_BAL),
        average_credit_utilization=_ratio(
            bills.clip(lower=0).mean(axis=1, skipna=False), data.LIMIT_BAL
        ),
        max_payment_delay=delays.max(axis=1, skipna=False),
        delayed_months=late.sum(axis=1, skipna=False),
        total_payment=payments.sum(axis=1, skipna=False),
        average_bill=bills.mean(axis=1, skipna=False),
        balance_trend=bills.BILL_AMT1 - bills.BILL_AMT6,
        payment_to_bill=ratio,
        payment_to_bill_missing=ratio.isna().astype(float),
        recent_delay_change=late[STATUSES[:3]].sum(axis=1, skipna=False)
        - late[STATUSES[3:]].sum(axis=1, skipna=False),
    )
    if np.isinf(result.to_numpy()).any():
        raise ValueError("Financial feature overflow")
    return result


class RepaymentFeatures(TransformerMixin, BaseEstimator):
    """Validate and order raw inputs, optionally appending row-level summaries."""

    def __init__(self, enriched=True):
        self.enriched = enriched

    def fit(self, X, y=None):
        _ordered(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(INPUTS)
        return self

    def transform(self, X):
        check_is_fitted(self)
        data = _ordered(X)
        return _enrich(data) if self.enriched else data

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return np.asarray(INPUTS + (DERIVED if self.enriched else []), dtype=object)
