"""Authenticated HTTP API client connecting Streamlit UI to FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx


class SentinelAPIError(RuntimeError):
    """Structured error raised when SentinelAI backend API fails or is unreachable."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class SentinelAPIClient:
    """Thin HTTP client wrapping SentinelAI FastAPI endpoints."""

    def __init__(self, base_url: str | None = None, token: str | None = None) -> None:
        self.base_url = (base_url or os.getenv("API_BASE_URL", "http://localhost:8000")).rstrip("/")
        self.token = token

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.request(method, url, headers=self._headers(), **kwargs)
        except httpx.TimeoutException as exc:
            raise SentinelAPIError(
                f"Request timed out contacting SentinelAI backend at {self.base_url} (timeout=30s)."
            ) from exc
        except httpx.RequestError as exc:
            raise SentinelAPIError(
                f"SentinelAI backend API is unreachable at {self.base_url}. Verify the FastAPI server is running ({exc})."
            ) from exc

        if resp.status_code >= 400:
            detail = resp.text
            try:
                body = resp.json()
                detail = body.get("message") or body.get("detail") or resp.text
                if resp.status_code == 422 and isinstance(body.get("details"), list) and "Input payload failed schema validation." == detail:
                    fields = "; ".join(
                        f"{'.'.join(str(x) for x in e.get('loc', []) if x != 'body')}: {e.get('msg')}"
                        for e in body["details"][:3]
                    )
                    if fields:
                        detail = f"{detail} ({fields})"
            except Exception:
                pass
            raise SentinelAPIError(f"API {resp.status_code}: {detail}", status_code=resp.status_code)
        return resp.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/health")

    def login(self, email: str, password: str) -> dict[str, Any]:
        return self._request("POST", "/api/v1/auth/login", json={"email": email, "password": password})

    def get_me(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/auth/me")

    def analyze_transaction(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/transactions/analyze", json=payload)

    def analyze_batch(self, transactions: list[dict[str, Any]]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/transactions/batch", json={"transactions": transactions})

    def list_transactions(
        self,
        limit: int = 100,
        offset: int = 0,
        customer_id: str | None = None,
        risk_category: str | None = None,
        is_fraud_predicted: bool | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if customer_id:
            params["customer_id"] = customer_id
        if risk_category and risk_category != "All":
            params["risk_category"] = risk_category
        if is_fraud_predicted is not None:
            params["is_fraud_predicted"] = is_fraud_predicted
        return self._request("GET", "/api/v1/transactions", params=params)

    def get_transaction(self, transaction_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/transactions/{transaction_id}")

    def list_alerts(
        self,
        status: str | None = None,
        risk_category: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status and status != "All":
            params["status"] = status
        if risk_category and risk_category != "All":
            params["risk_category"] = risk_category
        return self._request("GET", "/api/v1/fraud/alerts", params=params)

    def decide_alert(
        self, alert_id: int, decision: str, confirm_human_approval: bool, notes: str = ""
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/fraud/alerts/{alert_id}/decision",
            json={
                "decision": decision,
                "confirm_human_approval": confirm_human_approval,
                "notes": notes or None,
            },
        )

    def get_overview(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/analytics/overview")

    def get_audit_logs(self, limit: int = 100) -> dict[str, Any]:
        return self._request("GET", "/api/v1/analytics/audit-logs", params={"limit": limit})

    def list_customers(self, limit: int = 100) -> dict[str, Any]:
        return self._request("GET", "/api/v1/customers", params={"limit": limit})

    def get_customer_behavior(
        self, customer_id: str, as_of: str | None = None
    ) -> dict[str, Any]:
        params = {"as_of": as_of} if as_of else None
        return self._request("GET", f"/api/v1/customers/{customer_id}/behavior", params=params)

    def evaluate_customer_behavior(
        self, customer_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        return self._request(
            "POST", f"/api/v1/customers/{customer_id}/behavior/evaluate", json=payload
        )

    def get_models_performance(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models/performance")

    def get_global_shap(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models/explainability/global")

    def get_drift_report(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models/drift")

    def promote_model(self, model_id: int, confirm: bool, notes: str = "") -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/models/{model_id}/promote",
            json={"confirm_validation_passed": confirm, "notes": notes or None},
        )

    def submit_model_for_approval(self, model_id: int, notes: str = "") -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/models/{model_id}/submit-approval",
            json={"notes": notes or None},
        )

    def rollback_model(self, model_id: int, confirm: bool, reason: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/models/{model_id}/rollback",
            json={"confirm_rollback": confirm, "reason": reason},
        )

    def get_model_monitoring(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models/monitoring")

    def submit_ground_truth_label(
        self,
        transaction_id: str,
        actual_is_fraud: bool,
        label_source: str = "chargeback_confirmed",
        notes: str = "",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/models/monitoring/feedback",
            json={
                "transaction_id": transaction_id,
                "actual_is_fraud": actual_is_fraud,
                "label_source": label_source,
                "notes": notes or None,
            },
        )

    def get_mlflow_runs(self, limit: int = 25) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models/mlflow/runs", params={"limit": limit})

    def get_mlflow_registry(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models/mlflow/registry")

    def get_model_integrity(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models/integrity")

    def get_graph_overview(self, top_k: int = 12) -> dict[str, Any]:
        return self._request("GET", "/api/v1/graph/overview", params={"top_k": top_k})

    def get_customer_graph(
        self, customer_id: str, exclude_transaction_id: str | None = None
    ) -> dict[str, Any]:
        params = {"exclude_transaction_id": exclude_transaction_id} if exclude_transaction_id else None
        return self._request("GET", f"/api/v1/graph/entity/{customer_id}", params=params)

    def investigate_transaction(self, transaction_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/assistant/investigate/{transaction_id}")
