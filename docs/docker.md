# Run the scoring API in Docker

Use a local Linux container engine, for example Docker Desktop in Linux mode.
Build from the repository root. The image uses pinned Python and uv base digests,
the existing production lock and libgomp for XGBoost. The project lock also pulls
a Linux NCCL package through XGBoost. The selected forest runs on CPU.

```powershell
docker version
docker build -t credit-risk-scoring:v1 .
```

The build context allows only the runtime sources, dependency files, Dockerfile
and synthetic example. The model and manifest are private runtime inputs.
Use the original, trusted v1 files. The application rejects a hash mismatch.

## Start a local container

```powershell
$release = (Resolve-Path .\artifacts\policy\v1).Path
docker run --rm -d --name credit-risk-local `
  --read-only --cap-drop=ALL --security-opt=no-new-privileges `
  --publish 127.0.0.1:8000:8000 `
  --mount "type=bind,src=$release\model.joblib,dst=/app/artifacts/policy/v1/model.joblib,readonly" `
  --mount "type=bind,src=$release\manifest.json,dst=/app/artifacts/policy/v1/manifest.json,readonly" `
  credit-risk-scoring:v1
```

The service listens on port 8000 inside the container. Only the local host
can reach the published port. Use a free host port if Uvicorn is already running.
The process runs as UID 10001 and has a read-only filesystem. No credentials,
client rows or trained weights are copied into the image.

## Check the service

Wait for the built-in health check to report healthy. A 503 response indicates
a missing or incompatible release. Check both file mounts and versions, then
recreate the container. Do not disable digest checks.

```powershell
docker inspect --format '{{.State.Health.Status}}' credit-risk-local
docker exec credit-risk-local id -u
Invoke-RestMethod http://127.0.0.1:8000/health
$body = Get-Content -Raw examples/predict.json
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
docker stop credit-risk-local
```

See the [API guide](api.md) for Swagger, the expected response and error codes.
There is no public deployment, authentication or TLS. Use synthetic requests.

## Explicit integration test

With the image built and the original local policy directory present, run

```powershell
uv run --locked python -m pytest -q -s tests/docker_integration.py
```

This separate test checks the unmounted image, starts a temporary read-only
container on a dynamic loopback port and verifies the two mounts, readiness,
Swagger, OpenAPI, invalid input and direct pipeline parity for three synthetic
histories. It stops only the container it created. CI runs the offline tests
without the private release or Docker.
