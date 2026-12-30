"""Configurable 5-tier operational risk policy persisted cleanly without schema migrations."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from backend.app.core.config import ROOT_DIR

POLICY_FILE = ROOT_DIR / "risk_policy.json"
_LOCK = threading.Lock()

DEFAULT_POLICY: dict[str, Any] = {
    "very_low_max": 20,
    "low_max": 40,
    "medium_max": 60,
    "high_max": 80,
    "currency_symbol": "USD",
    "human_approval_required_for_block": True,
}


def validate_policy_payload(data: dict[str, Any]) -> dict[str, Any]:
    vl = int(data.get("very_low_max", DEFAULT_POLICY["very_low_max"]))
    lo = int(data.get("low_max", DEFAULT_POLICY["low_max"]))
    md = int(data.get("medium_max", DEFAULT_POLICY["medium_max"]))
    hi = int(data.get("high_max", DEFAULT_POLICY["high_max"]))
    if not (0 <= vl < lo < md < hi < 100):
        raise ValueError(
            "Thresholds must satisfy 0 <= very_low_max < low_max < medium_max < high_max < 100."
        )
    currency = str(data.get("currency_symbol", "USD")).upper()
    if currency not in ("USD", "INR"):
        currency = "USD"
    # Safety invariant: simulated blocking always requires human approval.
    return {
        "very_low_max": vl,
        "low_max": lo,
        "medium_max": md,
        "high_max": hi,
        "currency_symbol": currency,
        "human_approval_required_for_block": True,
    }


def load_risk_policy() -> dict[str, Any]:
    with _LOCK:
        if not POLICY_FILE.exists():
            return dict(DEFAULT_POLICY)
        try:
            raw = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
            return validate_policy_payload(raw)
        except Exception:
            return dict(DEFAULT_POLICY)


def save_risk_policy(data: dict[str, Any]) -> dict[str, Any]:
    cleaned = validate_policy_payload(data)
    with _LOCK:
        POLICY_FILE.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    return cleaned


def classify_5tier(risk_score: int, policy: dict[str, Any] | None = None) -> dict[str, str]:
    p = policy or load_risk_policy()
    s = int(risk_score)
    if s <= p["very_low_max"]:
        return {"tier": "Very Low", "action": "Approve", "tone": "very_low"}
    if s <= p["low_max"]:
        return {"tier": "Low", "action": "Approve", "tone": "low"}
    if s <= p["medium_max"]:
        return {"tier": "Medium", "action": "Additional Verification", "tone": "medium"}
    if s <= p["high_max"]:
        return {"tier": "High", "action": "Manual Review", "tone": "high"}
    return {"tier": "Critical", "action": "Hold / Block (Approval Required)", "tone": "critical"}
