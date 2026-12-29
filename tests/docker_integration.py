"""Explicit local Docker integration test. Start and stop only the test container."""

import json
import subprocess
import time

import httpx

from credit_risk.api import RELEASE, load_release
from credit_risk.check_api import check
from credit_risk.policy_report import verified_release

IMAGE = "credit-risk-scoring:v1"


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def test_container():
    _, tables = verified_release()
    pipeline = load_release().model
    endpoint = json.loads(docker("context", "inspect"))[0]["Endpoints"]["docker"]["Host"]
    if not endpoint.startswith(("npipe://", "unix://")):
        raise RuntimeError("Use a local Docker engine")
    image = docker("image", "inspect", "--format", "{{.Id}}", IMAGE)
    docker(
        "run",
        "--rm",
        "--network",
        "none",
        image,
        "python",
        "-c",
        "import os, pathlib, xgboost; assert os.getuid()==10001; "
        "assert not any(pathlib.Path('artifacts/policy/v1').iterdir()); "
        "assert not pathlib.Path('data').exists()",
    )
    mounts = []
    for name in ("model.joblib", "manifest.json"):
        mounts.extend(
            [
                "--mount",
                f"type=bind,src={RELEASE / name},dst=/app/artifacts/policy/v1/{name},readonly",
            ]
        )
    cid = docker(
        "run",
        "--rm",
        "-d",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "-p",
        "127.0.0.1::8000",
        *mounts,
        image,
    )
    try:
        address = docker("port", cid, "8000/tcp")
        assert address.startswith("127.0.0.1:")
        mounted = json.loads(docker("inspect", "--format", "{{json .Mounts}}", cid))
        assert len(mounted) == 2 and all(not m["RW"] for m in mounted)
        with httpx.Client(base_url="http://" + address, trust_env=False) as client:
            check(client, pipeline, tables["official"]["threshold"])
        for _ in range(30):
            if docker("inspect", "--format", "{{.State.Health.Status}}", cid) == "healthy":
                break
            time.sleep(1)
        else:
            raise AssertionError("Container health check failed")
    finally:
        docker("stop", cid)
