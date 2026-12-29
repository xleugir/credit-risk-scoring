from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from credit_risk.data import AUDIT, BILLS, INPUTS, PAYMENTS, STATUSES, TARGET
from credit_risk.features import DERIVED, RepaymentFeatures
from credit_risk.preprocessing import build_pipeline


@pytest.fixture
def accounts():
    df = pd.DataFrame(
        [[100, 2, 1, 0, -1, -2, 0, 120, 50, -10, 0, 30, 40, 25, 5, 0, 10, 5, 15]] * 4,
        columns=INPUTS,
        index=[10, 20, 30, 40],
        dtype=float,
    )
    df["LIMIT_BAL"] = [100.0, 200.0, 300.0, 400.0]
    df["PAY_0"] = [2.0, 0.0, 2.0, 0.0]
    return df


def test_manual_features_and_batch_independence(accounts):
    original = accounts.copy()
    f = RepaymentFeatures()
    with pytest.raises(NotFittedError):
        f.transform(accounts)
    z = f.fit_transform(accounts)
    np.testing.assert_allclose(z.loc[10, DERIVED], [1.2, 0.4, 2, 2, 60, 230 / 6, 80, 0.5, 0, 2])
    pd.testing.assert_frame_equal(z.loc[[10]], f.transform(accounts.loc[[10], INPUTS[::-1]]))
    pd.testing.assert_frame_equal(original, accounts)
    assert list(z) == list(f.get_feature_names_out()) == INPUTS + DERIVED
    assert list(RepaymentFeatures(False).fit_transform(accounts)) == INPUTS


@pytest.mark.parametrize("extra", ["ID", TARGET, *AUDIT])
def test_forbidden_fields(accounts, extra):
    f = RepaymentFeatures().fit(accounts)
    bad = accounts.assign(**{extra: 0})
    with pytest.raises(ValueError):
        f.transform(bad)
    with pytest.raises(ValueError):
        clone(f).fit(bad)


def test_schema(accounts):
    for bad in [
        accounts.drop(columns="PAY_0"),
        accounts.rename(columns={"PAY_2": "PAY_0"}),
        accounts.assign(LIMIT_BAL=np.inf),
    ]:
        with pytest.raises(ValueError):
            RepaymentFeatures().fit(bad)


def test_signed_amounts_and_invalid_denominators(accounts):
    accounts["LIMIT_BAL"] = [0.0, -1.0, 100.0, 100.0]
    accounts["BILL_AMT2"] = [0.0, -10.0, 10.0, np.nan]
    accounts.loc[30, ["BILL_AMT1", "PAY_AMT1"]] = [-20.0, -5.0]
    z = RepaymentFeatures().fit_transform(accounts)
    assert z.loc[[10, 20], DERIVED[:2]].isna().all().all()
    assert z.payment_to_bill_missing.tolist() == [1, 1, 0, 1]
    assert z.payment_to_bill.isna().tolist() == [True, True, False, True]
    assert z.loc[30, "payment_to_bill"] == -0.5
    assert z.loc[30, "credit_utilization"] == 0
    assert z.loc[30, "balance_trend"] == -60
    assert z.loc[30, "total_payment"] == 30
    assert not np.isinf(z.to_numpy()).any()


def test_recent_change_and_incomplete_history(accounts):
    accounts.loc[10, STATUSES] = [-1, -2, 0, 2, 1, 2]
    accounts.loc[20, STATUSES] = 0
    accounts.loc[30, [STATUSES[0], BILLS[-1], PAYMENTS[-1]]] = np.nan
    z = RepaymentFeatures().fit_transform(accounts)
    assert z.recent_delay_change.loc[10] == -3
    assert z.max_payment_delay.loc[20] == z.delayed_months.loc[20] == 0
    assert z.loc[30, ["delayed_months", "average_bill", "total_payment"]].isna().all()


@pytest.mark.parametrize("family", ["linear", "tree"])
@pytest.mark.parametrize("enriched", [True, False])
def test_fold_isolation_and_unknown_status(accounts, family, enriched):
    fit = accounts.iloc[:3].copy()
    fit.loc[20, "LIMIT_BAL"] = np.nan
    fit["BILL_AMT2"] = 0.0
    held = accounts.iloc[[3]].assign(PAY_0=99.0, LIMIT_BAL=1000000.0)
    pipe = build_pipeline(family, enriched=enriched)
    train = pipe.fit_transform(fit)
    transformed = pipe.transform(held)
    names = pipe.get_feature_names_out()
    assert np.isfinite(transformed).all() and np.isfinite(train).all()
    assert train.shape[1] == transformed.shape[1] == len(set(names))
    assert not any("99" in name for name in names)
    assert (transformed[:, np.char.startswith(names.astype(str), "status__PAY_0_")] == 0).all()
    num = pipe["columns"].named_transformers_["numeric"]
    assert num["impute"].statistics_[0] == 200
    if family == "linear":
        assert num["scale"].mean_[0] == 200
        np.testing.assert_allclose(train[:, 0].std(), 1)
    else:
        assert "scale" not in num.named_steps
        assert transformed[0, 0] == 1000000
    np.testing.assert_allclose(train, pipe.transform(fit[INPUTS[::-1]]))


@pytest.mark.parametrize(
    "family,model",
    [("linear", LogisticRegression()), ("tree", DecisionTreeClassifier(random_state=42))],
)
def test_serialized_prediction_parity(accounts, family, model):
    pipe = build_pipeline(family, estimator=clone(model)).fit(accounts, [0, 1, 0, 1])
    buffer = BytesIO()
    joblib.dump(pipe, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)
    np.testing.assert_array_equal(
        pipe.predict_proba(accounts), restored.predict_proba(accounts[INPUTS[::-1]])
    )
    np.testing.assert_array_equal(pipe.predict(accounts), restored.predict(accounts))
