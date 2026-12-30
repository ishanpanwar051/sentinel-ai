"""Validation tests for Phase 13 Docker Compose, multi-stage Dockerfiles, CI/CD workflow & HTTP MLflow health."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_docker_compose_topology_and_cli_validation() -> None:
    compose_path = ROOT_DIR / "docker-compose.yml"
    assert compose_path.exists()
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    services = data.get("services", {})
    expected_services = {"postgres", "redis", "mlflow", "backend", "dashboard"}
    assert expected_services.issubset(services.keys())

    for svc_name in expected_services:
        svc = services[svc_name]
        assert svc.get("restart") == "unless-stopped", f"{svc_name} missing restart policy"
        assert "healthcheck" in svc, f"{svc_name} missing healthcheck"
        assert "mem_limit" in svc and "cpus" in svc, f"{svc_name} missing resource caps"
        assert "logging" in svc and svc["logging"].get("driver") == "json-file", (
            f"{svc_name} missing json-file rotated logging"
        )

    assert set(services["backend"]["depends_on"].keys()) == {"postgres", "redis", "mlflow"}
    for dep in services["backend"]["depends_on"].values():
        assert dep["condition"] == "service_healthy"
    assert services["dashboard"]["depends_on"]["backend"]["condition"] == "service_healthy"

    volumes = data.get("volumes", {})
    assert {
        "sentinel_pg_data",
        "sentinel_redis_data",
        "sentinel_mlflow_data",
        "sentinel_models_data",
    }.issubset(volumes.keys())

    if shutil.which("docker"):
        proc = subprocess.run(
            ["docker", "compose", "config", "--quiet"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"docker compose config failed: {proc.stderr}"


def test_dockerfiles_multistage_nonroot_and_entrypoint() -> None:
    for df_name in ("backend.Dockerfile", "dashboard.Dockerfile", "mlflow.Dockerfile"):
        text = (ROOT_DIR / "docker" / df_name).read_text(encoding="utf-8")
        assert "AS builder" in text, f"{df_name} missing builder stage"
        assert "AS runtime" in text, f"{df_name} missing runtime stage"
        assert "USER sentinel" in text, f"{df_name} missing non-root USER sentinel"
        assert "HEALTHCHECK" in text, f"{df_name} missing HEALTHCHECK"

    entrypoint_bytes = (ROOT_DIR / "docker" / "backend-entrypoint.sh").read_bytes()
    assert b"\r\n" not in entrypoint_bytes, "backend-entrypoint.sh must use LF endings"
    entrypoint_text = entrypoint_bytes.decode("utf-8")
    assert entrypoint_text.startswith("#!/bin/sh")
    assert "alembic -c backend/alembic.ini upgrade head" in entrypoint_text
    assert "exec \"$@\"" in entrypoint_text

    dockerignore = (ROOT_DIR / ".dockerignore").read_text(encoding="utf-8")
    for pattern in (".git", "__pycache__", ".env", "*.db"):
        assert pattern in dockerignore

    assert (ROOT_DIR / "docs" / "deployment.md").exists()


def test_github_actions_ci_workflow() -> None:
    ci_path = ROOT_DIR / ".github" / "workflows" / "ci.yml"
    assert ci_path.exists()
    wf = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    jobs = wf.get("jobs", {})
    assert "lint-and-test" in jobs
    assert "docker-validation" in jobs

    lint_script = "\n".join(s.get("run", "") for s in jobs["lint-and-test"]["steps"])
    assert "pip install -r requirements.txt" in lint_script
    assert "ruff check" in lint_script
    assert "alembic" in lint_script
    assert "pytest" in lint_script

    docker_steps = jobs["docker-validation"]["steps"]
    docker_dump = yaml.safe_dump(docker_steps)
    assert "docker compose config --quiet" in docker_dump
    assert "docker/backend.Dockerfile" in docker_dump
    assert "docker/dashboard.Dockerfile" in docker_dump
    assert "docker/mlflow.Dockerfile" in docker_dump


@pytest.mark.asyncio
async def test_health_endpoint_mlflow_http_server_probe(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.app.core.config import get_settings

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, url: str) -> httpx.Response:
            assert url == "http://mlflow:5000/health"
            return httpx.Response(200, text="OK")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    get_settings.cache_clear()
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    try:
        resp = await api_client.get("/api/v1/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["mlflow"]["mode"] == "http_server"
        assert body["mlflow"]["store_ready"] is True
        assert body["mlflow"]["detail"] == "http_200"
    finally:
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        get_settings.cache_clear()
