# Local scoring API

Run from the repository root with Python 3.12 and the trusted local v1 release.
The private repository does not include fitted objects. Keep the two original files
`model.joblib` and `manifest.json` in `artifacts/policy/v1/`. Never deserialize an
untrusted pickle or replace the pinned digest to bypass a mismatch.

```powershell
uv sync --locked
uv run --locked uvicorn credit_risk.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open [Swagger UI](http://127.0.0.1:8000/docs) and expand POST /predict to try the
embedded synthetic example. The schema is also available at
[OpenAPI JSON](http://127.0.0.1:8000/openapi.json). Swagger's browser assets require
network access. Inference uses only local resources. Use another terminal for calls.

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod -Uri "$base/health"
$body = Get-Content -Raw -Path examples/predict.json
Invoke-RestMethod -Method Post -Uri "$base/predict" -ContentType 'application/json' -Body $body
```

## Input contract

Supply exactly the 19 keys in [the invented example](../examples/predict.json).
Use JSON numbers, without strings, booleans, nulls or non-finite values.
The [field guide](data.md) maps the six months from September to April 2005.
LIMIT_BAL must be positive. BILL_AMT1–6 can be negative, including credit balances.
PAY_AMT1–6 must be nonnegative. All amounts use NT dollars.
PAY_0 and PAY_2–6 are integer codes from -2 through 9. Positive codes denote
delays, -1 means on time, and -2 and 0 retain their undocumented meanings.
ID, outcome, demographics, derived features and threshold overrides are rejected.

## Response and verification

The example produces the following v1 response. This invented account is excluded
from performance reporting.

```json
{
  "probability_default": 0.5943313950789864,
  "risk_flag": true,
  "threshold": 0.15547311534621666,
  "model_version": "v1"
}
```

The service loads once per worker during startup. It checks the manifest digest,
feature code, dependency lock, package versions and model bytes before joblib
deserialization. Input order, classes and calibration method are also verified.
The complete pipeline builds financial features and returns the calibrated
probability of class 1. The risk flag uses the inclusive frozen threshold.
This historical simulation must not be used to approve or deny credit.

| Status | Meaning |
|---|---|
| 200 | Ready or successfully scored |
| 422 | Invalid request. Only recognized field names may appear in error details |
| 503 | Model missing or incompatible. Restore the original release and restart |
| 500 | Inference failed |

The application does not persist requests. Use synthetic data only. This local
demonstration has no authentication or TLS. Keep the server on loopback.
Stop Uvicorn with Ctrl+C.

```powershell
uv run --locked python -m pytest -q tests/test_api.py
uv run --locked python -m credit_risk.check_api
uv run --locked python -m credit_risk.check_api --url http://127.0.0.1:8000
```

The first command runs offline tests with a synthetic estimator. The next two
require the local release, including the verified policy metadata. They compare
three synthetic histories against direct pipeline predictions using TestClient
and a running HTTP server respectively. Neither command accesses client records.
