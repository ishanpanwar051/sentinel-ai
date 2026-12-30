"""
Causal customer behavioural profiling & feature extraction shared across offline training and online inference.

Guarantees:
1. Only transactions strictly preceding the current transaction timestamp are used (zero data leakage).
2. Computes rolling windows (10m, 1h, 24h, 7d, 30d), frequency, timing, devices, locations,
   spending patterns, velocity, historical spending deviations, and 6 structured risk indicators.
3. When no prior customer history exists, returns an explicit insufficient-history status
   (`behavioural_analysis_available=False`, `status="UNAVAILABLE_NO_HISTORY"`,
   `history_status="INSUFFICIENT_HISTORY"`) rather than inventing false baselines.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd


def extract_ip_prefix(ip_address: str | None) -> str:
    """Return /16 IPv4 prefix or safe unknown token."""
    if not ip_address or not isinstance(ip_address, str):
        return "unknown"
    parts = ip_address.strip().split(".")
    if len(parts) >= 2:
        return f"{parts[0]}.{parts[1]}"
    return ip_address.strip()[:16] or "unknown"


def infer_device_type(device_info: str | None, explicit_type: str | None = None) -> str:
    """Infer coarse device type cleanly from device description."""
    if explicit_type and str(explicit_type).strip():
        return str(explicit_type).strip().lower()
    if not device_info:
        return "unknown"
    text = str(device_info).lower()
    if any(k in text for k in ("headless", "bot", "selenium", "curl", "python", "emulator")):
        return "bot_emulator"
    if any(k in text for k in ("iphone", "android", "galaxy", "pixel", "mobile", "ios")):
        return "mobile"
    if any(k in text for k in ("ipad", "tablet")):
        return "tablet"
    if any(k in text for k in ("mac", "windows", "linux", "chrome", "edge", "firefox", "safari", "desktop")):
        return "desktop"
    return "unknown"


def infer_merchant_category(merchant_id: str | None, explicit_category: str | None = None) -> str:
    """Infer merchant category when omitted in API requests."""
    if explicit_category and str(explicit_category).strip():
        return str(explicit_category).strip().lower()
    if not merchant_id:
        return "unknown"
    m = str(merchant_id).upper()
    mapping = {
        "GROC": "groceries",
        "DIN": "restaurants",
        "UTIL": "utilities",
        "TRV": "travel",
        "RET": "retail",
        "ELC": "electronics",
        "DIG": "digital_goods",
        "LUX": "luxury_retail",
        "CRP": "crypto_exchange",
    }
    for code, cat in mapping.items():
        if code in m:
            return cat
    return "retail"


def _circular_hour_distance(h1: int, h2: float) -> float:
    diff = abs(h1 - h2) % 24.0
    return min(diff, 24.0 - diff)


def ensure_utc(ts: datetime | str | pd.Timestamp) -> datetime:
    if isinstance(ts, pd.Timestamp):
        dt = ts.to_pydatetime()
    elif isinstance(ts, str):
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    else:
        dt = ts
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _window_amount_stats(items: list[tuple[datetime, float]]) -> dict[str, Any]:
    """Compute exact aggregate amount stats across a subset of (timestamp, amount) pairs."""
    if not items:
        return {
            "count": 0,
            "spend": 0.0,
            "avg_amount": None,
            "max_amount": None,
            "min_amount": None,
        }
    amts = [amt for _, amt in items]
    total = sum(amts)
    return {
        "count": len(amts),
        "spend": round(total, 2),
        "avg_amount": round(total / len(amts), 2),
        "max_amount": round(max(amts), 2),
        "min_amount": round(min(amts), 2),
    }


def _ranked_keys(counts: Counter[str], fallback: set[str], limit: int = 15) -> list[str]:
    if counts:
        return [key for key, _ in counts.most_common(limit)]
    return sorted(fallback)[:limit]


@dataclass
class CustomerHistoryState:
    """Streaming causal history state for one customer."""

    count: int = 0
    sum_amount: float = 0.0
    sum_sq_amount: float = 0.0
    max_amount: float = 0.0
    min_amount: float = math.inf
    first_timestamp: datetime | None = None
    last_timestamp: datetime | None = None
    recent_tx_30d: deque[tuple[datetime, float]] = field(default_factory=deque)
    recent_failed_24h: deque[datetime] = field(default_factory=deque)
    known_devices: set[str] = field(default_factory=set)
    known_locations: set[str] = field(default_factory=set)
    known_ip_prefixes: set[str] = field(default_factory=set)
    device_counts: Counter[str] = field(default_factory=Counter)
    location_counts: Counter[str] = field(default_factory=Counter)
    ip_prefix_counts: Counter[str] = field(default_factory=Counter)
    hour_counts: Counter[int] = field(default_factory=Counter)
    merchant_category_counts: Counter[str] = field(default_factory=Counter)
    payment_method_counts: Counter[str] = field(default_factory=Counter)
    weekend_count: int = 0
    night_count: int = 0
    hour_sin_sum: float = 0.0
    hour_cos_sum: float = 0.0
    inter_tx_hours: deque[float] = field(default_factory=lambda: deque(maxlen=200))
    recent_amounts: deque[float] = field(default_factory=lambda: deque(maxlen=200))
    recent_events_24h: deque[tuple[datetime, float, str, str, str, str]] = field(
        default_factory=lambda: deque(maxlen=200)
    )

    def prune(self, current_ts: datetime) -> None:
        ref = ensure_utc(current_ts)
        cutoff_30d = ref - timedelta(days=30)
        while self.recent_tx_30d and self.recent_tx_30d[0][0] < cutoff_30d:
            self.recent_tx_30d.popleft()
        cutoff_24h = ref - timedelta(hours=24)
        while self.recent_failed_24h and self.recent_failed_24h[0] < cutoff_24h:
            self.recent_failed_24h.popleft()
        while self.recent_events_24h and self.recent_events_24h[0][0] < cutoff_24h:
            self.recent_events_24h.popleft()

    @property
    def median_amount(self) -> float | None:
        if not self.recent_amounts:
            return None
        return float(np.median(np.asarray(self.recent_amounts, dtype=np.float64)))

    @property
    def iqr_amount(self) -> float | None:
        if len(self.recent_amounts) < 4:
            return None
        arr = np.asarray(self.recent_amounts, dtype=np.float64)
        return float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25))

    @property
    def mad_amount(self) -> float | None:
        if len(self.recent_amounts) < 3:
            return None
        arr = np.asarray(self.recent_amounts, dtype=np.float64)
        med = float(np.median(arr))
        return float(np.median(np.abs(arr - med)))

    def robust_amount_zscore(self, amount: float) -> float:
        """Modified Z-score using median/MAD (resistant to single historical spikes)."""
        med = self.median_amount
        mad = self.mad_amount
        if med is None or mad is None or len(self.recent_amounts) < 3:
            return 0.0
        scale = max(mad, 5.0)
        return float(np.clip(0.6745 * (amount - med) / scale, -10.0, 25.0))

    @property
    def avg_amount(self) -> float:
        return self.sum_amount / self.count if self.count > 0 else 0.0

    @property
    def min_amount_value(self) -> float:
        if self.count == 0 or not math.isfinite(self.min_amount):
            return 0.0
        return self.min_amount

    @property
    def std_amount(self) -> float:
        if self.count < 2:
            return 0.0
        mean = self.avg_amount
        var = max((self.sum_sq_amount / self.count) - (mean * mean), 0.0)
        return math.sqrt(var)

    @property
    def typical_hour(self) -> float | None:
        if self.count == 0:
            return None
        angle = math.atan2(self.hour_sin_sum / self.count, self.hour_cos_sum / self.count)
        hour = (angle / (2.0 * math.pi)) * 24.0
        return hour % 24.0

    def typical_hours(self, top_k: int = 4) -> list[int]:
        if not self.hour_counts:
            return []
        return [hr for hr, _ in self.hour_counts.most_common(top_k)]

    @property
    def weekend_tx_ratio(self) -> float:
        return self.weekend_count / self.count if self.count > 0 else 0.0

    @property
    def night_tx_ratio(self) -> float:
        return self.night_count / self.count if self.count > 0 else 0.0

    @property
    def median_inter_tx_hours(self) -> float | None:
        if not self.inter_tx_hours:
            return None
        return float(np.median(list(self.inter_tx_hours)))

    def frequency_rates(self, reference_ts: datetime) -> tuple[float, float]:
        """Return (tx_frequency_per_day, tx_frequency_per_week) up to reference_ts."""
        if self.count == 0 or self.first_timestamp is None:
            return 0.0, 0.0
        ref = ensure_utc(reference_ts)
        span_days = max((ref - self.first_timestamp).total_seconds() / 86400.0, 1.0)
        per_day = self.count / span_days
        return round(per_day, 4), round(per_day * 7.0, 4)

    def rolling_window_snapshot(
        self, reference_ts: datetime, *, strict_before: bool = True
    ) -> dict[str, Any]:
        """Compute rolling window counts and amount statistics relative to `reference_ts`."""
        ref = ensure_utc(reference_ts)
        cutoff_10m = ref - timedelta(minutes=10)
        cutoff_1h = ref - timedelta(hours=1)
        cutoff_24h = ref - timedelta(hours=24)
        cutoff_7d = ref - timedelta(days=7)
        cutoff_30d = ref - timedelta(days=30)

        eligible = [
            (t, a)
            for t, a in self.recent_tx_30d
            if t >= cutoff_30d and (t < ref if strict_before else t <= ref)
        ]
        items_7d = [(t, a) for t, a in eligible if t >= cutoff_7d]
        tx_10m = sum(1 for t, _ in eligible if t >= cutoff_10m)
        tx_1h = sum(1 for t, _ in eligible if t >= cutoff_1h)
        tx_24h = sum(1 for t, _ in eligible if t >= cutoff_24h)

        stats_7d = _window_amount_stats(items_7d)
        stats_30d = _window_amount_stats(eligible)
        return {
            "windows_evaluated": ["10m", "1h", "24h", "7d", "30d"],
            "tx_count_last_10m": tx_10m,
            "tx_count_last_1h": tx_1h,
            "tx_count_last_24h": tx_24h,
            "tx_count_last_7d": stats_7d["count"],
            "tx_count_last_30d": stats_30d["count"],
            "rolling_7d_spend": stats_7d["spend"],
            "rolling_7d_avg_amount": stats_7d["avg_amount"],
            "rolling_7d_max_amount": stats_7d["max_amount"],
            "rolling_7d_min_amount": stats_7d["min_amount"],
            "rolling_30d_spend": stats_30d["spend"],
            "rolling_30d_avg_amount": stats_30d["avg_amount"],
            "rolling_30d_max_amount": stats_30d["max_amount"],
            "rolling_30d_min_amount": stats_30d["min_amount"],
        }

    def spending_patterns_summary(self) -> dict[str, Any]:
        """Summarize historical temporal, device, location, category, and payment patterns."""
        return {
            "weekend_tx_ratio": round(self.weekend_tx_ratio, 4) if self.count > 0 else None,
            "night_tx_ratio": round(self.night_tx_ratio, 4) if self.count > 0 else None,
            "preferred_payment_methods": dict(self.payment_method_counts.most_common(5)),
            "preferred_merchant_categories": dict(self.merchant_category_counts.most_common(8)),
            "device_usage_counts": dict(self.device_counts.most_common(10)),
            "location_usage_counts": dict(self.location_counts.most_common(10)),
            "median_inter_tx_hours": (
                round(self.median_inter_tx_hours, 4)
                if self.median_inter_tx_hours is not None
                else None
            ),
        }

    def update(
        self,
        timestamp: datetime,
        amount: float,
        device_info: str | None,
        location: str | None,
        ip_address: str | None,
        tx_status: str = "completed",
        merchant_category: str | None = None,
        payment_method: str | None = None,
    ) -> None:
        """Append a completed/processed historical transaction into causal state."""
        ts = ensure_utc(timestamp)
        if self.last_timestamp is not None and ts >= self.last_timestamp:
            gap_hours = max((ts - self.last_timestamp).total_seconds() / 3600.0, 0.0)
            self.inter_tx_hours.append(gap_hours)

        self.count += 1
        self.sum_amount += amount
        self.sum_sq_amount += amount * amount
        if amount > self.max_amount:
            self.max_amount = amount
        if amount < self.min_amount:
            self.min_amount = amount
        if self.first_timestamp is None or ts < self.first_timestamp:
            self.first_timestamp = ts
        if self.last_timestamp is None or ts > self.last_timestamp:
            self.last_timestamp = ts

        self.recent_tx_30d.append((ts, amount))
        self.recent_amounts.append(amount)
        self.recent_events_24h.append(
            (
                ts,
                amount,
                str(tx_status).lower(),
                str(location or "").strip(),
                extract_ip_prefix(ip_address),
                str(merchant_category or "unknown").strip().lower(),
            )
        )
        if str(tx_status).lower() == "failed":
            self.recent_failed_24h.append(ts)

        if device_info and str(device_info).strip():
            dev = str(device_info).strip()
            self.known_devices.add(dev)
            self.device_counts[dev] += 1
        if location and str(location).strip():
            loc = str(location).strip()
            self.known_locations.add(loc)
            self.location_counts[loc] += 1
        ip_pref = extract_ip_prefix(ip_address)
        if ip_pref != "unknown":
            self.known_ip_prefixes.add(ip_pref)
            self.ip_prefix_counts[ip_pref] += 1

        if merchant_category and str(merchant_category).strip():
            self.merchant_category_counts[str(merchant_category).strip().lower()] += 1
        if payment_method and str(payment_method).strip():
            self.payment_method_counts[str(payment_method).strip().lower()] += 1

        if ts.weekday() >= 5:
            self.weekend_count += 1
        if ts.hour <= 5 or ts.hour >= 23:
            self.night_count += 1

        self.hour_counts[ts.hour] += 1
        angle = 2.0 * math.pi * (ts.hour / 24.0)
        self.hour_sin_sum += math.sin(angle)
        self.hour_cos_sum += math.cos(angle)
        self.prune(self.last_timestamp or ts)


def build_state_from_history(history_records: list[dict[str, Any]]) -> CustomerHistoryState:
    """Construct CustomerHistoryState from chronologically sorted historical records."""
    state = CustomerHistoryState()
    sorted_records = sorted(history_records, key=lambda r: ensure_utc(r["timestamp"]))
    for rec in sorted_records:
        m_cat = infer_merchant_category(rec.get("merchant_id"), rec.get("merchant_category"))
        p_method = rec.get("payment_method")
        state.update(
            timestamp=ensure_utc(rec["timestamp"]),
            amount=float(rec["amount"]),
            device_info=rec.get("device_info"),
            location=rec.get("location"),
            ip_address=rec.get("ip_address"),
            tx_status=str(rec.get("tx_status", rec.get("status", "completed"))),
            merchant_category=m_cat if m_cat != "unknown" else None,
            payment_method=str(p_method).strip().lower() if p_method else None,
        )
    return state


def _history_sufficiency_label(prior_count: int) -> str:
    if prior_count <= 0:
        return "INSUFFICIENT_HISTORY"
    if prior_count < 3:
        return "LIMITED_HISTORY"
    return "SUFFICIENT_HISTORY"


def compute_customer_behaviour_profile(
    history_records: list[dict[str, Any]],
    customer_id: str | None = None,
    reference_ts: datetime | None = None,
) -> dict[str, Any]:
    """
    Build a complete customer behavioural baseline profile from historical records.
    Returns explicit insufficient-history status when no history is available.
    """
    if not history_records:
        return {
            "customer_id": customer_id,
            "behavioural_analysis_available": False,
            "status": "UNAVAILABLE_NO_HISTORY",
            "history_status": "INSUFFICIENT_HISTORY",
            "insufficient_history": True,
            "baseline_reliable": False,
            "message": (
                f"Behavioural analysis unavailable for '{customer_id or 'customer'}': "
                "no historical transactions exist in the system."
            ),
            "tx_count": 0,
            "avg_amount": None,
            "max_amount": None,
            "min_amount": None,
            "std_amount": None,
            "tx_frequency_per_day": None,
            "tx_frequency_per_week": None,
            "typical_hour_utc": None,
            "typical_hours_utc": [],
            "common_devices": [],
            "common_locations": [],
            "common_ip_prefixes": [],
            "last_transaction_at": None,
            "rolling_stats": {},
            "spending_patterns": {},
        }

    state = build_state_from_history(history_records)
    eff_ref = ensure_utc(reference_ts) if reference_ts is not None else (
        state.last_timestamp or datetime.now(timezone.utc)
    )
    freq_day, freq_week = state.frequency_rates(eff_ref)
    rolling = state.rolling_window_snapshot(eff_ref, strict_before=False)
    patterns = state.spending_patterns_summary()
    typ_hr = state.typical_hour

    return {
        "customer_id": customer_id,
        "behavioural_analysis_available": True,
        "status": "AVAILABLE",
        "history_status": _history_sufficiency_label(state.count),
        "insufficient_history": False,
        "baseline_reliable": state.count >= 3,
        "message": f"Behavioural baseline computed across {state.count} historical transactions.",
        "tx_count": state.count,
        "avg_amount": round(state.avg_amount, 2),
        "max_amount": round(state.max_amount, 2),
        "min_amount": round(state.min_amount_value, 2),
        "std_amount": round(state.std_amount, 2),
        "tx_frequency_per_day": freq_day,
        "tx_frequency_per_week": freq_week,
        "typical_hour_utc": round(typ_hr, 1) if typ_hr is not None else None,
        "typical_hours_utc": state.typical_hours(),
        "common_devices": _ranked_keys(state.device_counts, state.known_devices),
        "common_locations": _ranked_keys(state.location_counts, state.known_locations),
        "common_ip_prefixes": _ranked_keys(state.ip_prefix_counts, state.known_ip_prefixes),
        "last_transaction_at": state.last_timestamp,
        "rolling_stats": rolling,
        "spending_patterns": patterns,
    }


def _make_indicator(
    *,
    available: bool,
    triggered: bool,
    severity: str,
    score_contribution: int,
    metric_value: Any,
    baseline_value: Any,
    reason: str | None,
) -> dict[str, Any]:
    if not available:
        return {
            "status": "INSUFFICIENT_HISTORY",
            "triggered": False,
            "severity": "none",
            "score_contribution": 0,
            "metric_value": None,
            "baseline_value": None,
            "reason": "Insufficient customer history prior to this transaction.",
        }
    return {
        "status": "AVAILABLE",
        "triggered": triggered,
        "severity": severity if triggered else "none",
        "score_contribution": score_contribution if triggered else 0,
        "metric_value": metric_value,
        "baseline_value": baseline_value,
        "reason": reason if triggered else None,
    }


def _evaluate_risk_indicators(
    *,
    has_history: bool,
    state: CustomerHistoryState | None,
    prior_count: int,
    amount: float,
    avg_amt: float,
    amt_ratio: float,
    amt_z: float,
    exceeds_max: int,
    amt_vs_rolling_7d_ratio: float,
    rolling_spend_change_pct: float | None,
    hour: int,
    typical_hr: float | None,
    is_unusual_hr: int,
    is_night_tx: int,
    device_info: str,
    device_type: str,
    is_new_device: int,
    location: str,
    is_new_location: int,
    is_new_ip: int,
    intl_mismatch: int,
    tx_10m: int,
    tx_1h: int,
    tx_24h: int,
    minutes_since_last: float | None,
    spending_vel_ratio: float,
    failed_24h: int,
) -> tuple[dict[str, Any], int, list[str], bool, bool]:
    """Compute all 6 structured behavioural risk indicators, composite score (0-100), and reasons."""
    if not has_history or state is None:
        empty_ind = {
            name: _make_indicator(
                available=False,
                triggered=False,
                severity="none",
                score_contribution=0,
                metric_value=None,
                baseline_value=None,
                reason=None,
            )
            for name in (
                "unusual_transaction_amount",
                "unusual_transaction_timing",
                "new_device_usage",
                "unusual_transaction_location",
                "rapid_repeated_transactions",
                "sudden_spending_change",
            )
        }
        cold_deviations: list[str] = []
        if failed_24h >= 1:
            cold_deviations.append(f"Multiple failed transactions reported ({failed_24h} in last 24h)")
        if intl_mismatch:
            cold_deviations.append(f"Cross-border location/home mismatch ({location or 'unknown'})")
        return empty_ind, 0, cold_deviations, False, False

    # 1. Unusual transaction amount
    amt_triggered = bool(amt_ratio >= 3.0 or exceeds_max == 1 or (prior_count >= 2 and amt_z >= 3.0))
    if amt_ratio >= 5.0 or (exceeds_max == 1 and amt_ratio >= 3.0) or amt_z >= 4.0:
        amt_sev, amt_pts = "high", 25
    elif amt_triggered:
        amt_sev, amt_pts = "medium", 16
    else:
        amt_sev, amt_pts = "none", 0
    amt_reason = (
        f"Unusual transaction amount (${amount:,.2f} vs customer average ${avg_amt:,.2f}, {amt_ratio:.1f}x baseline)"
    )

    # 2. Unusual transaction timing
    hr_dist = _circular_hour_distance(hour, typical_hr) if typical_hr is not None else 0.0
    timing_triggered = bool(
        is_unusual_hr == 1
        or (prior_count >= 2 and is_night_tx == 1 and state.night_tx_ratio < 0.20 and hr_dist >= 5.0)
        or (prior_count >= 3 and is_night_tx == 1 and state.night_tx_ratio < 0.20)
    )
    if timing_triggered and hr_dist >= 7.0 and is_night_tx == 1:
        tim_sev, tim_pts = "high", 18
    elif timing_triggered:
        tim_sev, tim_pts = "medium", 14
    else:
        tim_sev, tim_pts = "none", 0
    tim_reason = (
        f"Unusual transaction timing (hour {hour:02d}:00 UTC vs typical "
        f"{int(round(typical_hr)) if typical_hr is not None else 'N/A'}:00 UTC)"
    )

    # 3. New device usage
    dev_triggered = bool(is_new_device == 1)
    if dev_triggered and device_type == "bot_emulator":
        dev_sev, dev_pts = "high", 20
    elif dev_triggered:
        dev_sev, dev_pts = "medium", 15
    else:
        dev_sev, dev_pts = "none", 0
    dev_reason = f"New device usage ({device_info or 'unrecognized device'})"

    # 4. Unusual transaction location
    loc_triggered = bool(is_new_location == 1 or intl_mismatch == 1 or is_new_ip == 1)
    if is_new_location == 1 and intl_mismatch == 1:
        loc_sev, loc_pts = "high", 22
    elif is_new_location == 1 or intl_mismatch == 1:
        loc_sev, loc_pts = "medium", 15
    elif is_new_ip == 1:
        loc_sev, loc_pts = "low", 8
    else:
        loc_sev, loc_pts = "none", 0
    loc_reason = f"Unusual location ({location or 'unknown'})"

    # 5. Rapid repeated transactions
    is_rapid_repeat = bool(
        (minutes_since_last is not None and minutes_since_last <= 5.0)
        or tx_10m >= 2
        or tx_1h >= 2
        or tx_24h >= 6
    )
    if (minutes_since_last is not None and minutes_since_last <= 5.0 and tx_10m >= 2) or tx_1h >= 4:
        rap_sev, rap_pts = "high", 20
    elif is_rapid_repeat:
        rap_sev, rap_pts = "medium", 14
    else:
        rap_sev, rap_pts = "none", 0
    rap_reason = (
        f"Rapid repeated transactions ({tx_10m} in last 10m, {tx_1h} in last 1h, "
        f"{minutes_since_last:.1f} min since prior)"
        if minutes_since_last is not None
        else f"High transaction frequency ({tx_1h} in last 1h, {tx_24h} in last 24h)"
    )

    # 6. Sudden spending changes
    is_sudden_spend = bool(
        spending_vel_ratio >= 2.5
        or (prior_count >= 3 and amt_vs_rolling_7d_ratio >= 3.0)
        or (prior_count >= 3 and rolling_spend_change_pct is not None and rolling_spend_change_pct >= 200.0)
    )
    if spending_vel_ratio >= 4.0 or amt_vs_rolling_7d_ratio >= 5.0:
        spd_sev, spd_pts = "high", 20
    elif is_sudden_spend:
        spd_sev, spd_pts = "medium", 14
    else:
        spd_sev, spd_pts = "none", 0
    spd_reason = (
        f"Sudden spending behaviour change (7d spend velocity {spending_vel_ratio:.1f}x 30d baseline)"
    )

    indicators = {
        "unusual_transaction_amount": _make_indicator(
            available=True,
            triggered=amt_triggered,
            severity=amt_sev,
            score_contribution=amt_pts,
            metric_value=round(amt_ratio, 2),
            baseline_value=round(avg_amt, 2),
            reason=amt_reason,
        ),
        "unusual_transaction_timing": _make_indicator(
            available=True,
            triggered=timing_triggered,
            severity=tim_sev,
            score_contribution=tim_pts,
            metric_value=hour,
            baseline_value=round(typical_hr, 1) if typical_hr is not None else None,
            reason=tim_reason,
        ),
        "new_device_usage": _make_indicator(
            available=True,
            triggered=dev_triggered,
            severity=dev_sev,
            score_contribution=dev_pts,
            metric_value=device_info or "unknown",
            baseline_value=_ranked_keys(state.device_counts, state.known_devices, limit=5),
            reason=dev_reason,
        ),
        "unusual_transaction_location": _make_indicator(
            available=True,
            triggered=loc_triggered,
            severity=loc_sev,
            score_contribution=loc_pts,
            metric_value=location or "unknown",
            baseline_value=_ranked_keys(state.location_counts, state.known_locations, limit=5),
            reason=loc_reason,
        ),
        "rapid_repeated_transactions": _make_indicator(
            available=True,
            triggered=is_rapid_repeat,
            severity=rap_sev,
            score_contribution=rap_pts,
            metric_value={
                "tx_count_last_10m": tx_10m,
                "tx_count_last_1h": tx_1h,
                "minutes_since_last_tx": round(minutes_since_last, 2)
                if minutes_since_last is not None
                else None,
            },
            baseline_value=round(state.median_inter_tx_hours * 60.0, 2)
            if state.median_inter_tx_hours is not None
            else None,
            reason=rap_reason,
        ),
        "sudden_spending_change": _make_indicator(
            available=True,
            triggered=is_sudden_spend,
            severity=spd_sev,
            score_contribution=spd_pts,
            metric_value=round(spending_vel_ratio, 2),
            baseline_value=round(avg_amt, 2),
            reason=spd_reason,
        ),
    }

    total_score = sum(ind["score_contribution"] for ind in indicators.values())
    total_score += min(failed_24h * 5, 15)
    behavioural_risk_score = int(min(max(total_score, 0), 100))

    deviations: list[str] = []
    if amt_triggered:
        deviations.append(amt_reason)
    if is_rapid_repeat:
        deviations.append(rap_reason)
    if timing_triggered:
        deviations.append(tim_reason)
    if dev_triggered:
        deviations.append(dev_reason)
    if loc_triggered:
        deviations.append(loc_reason)
    if failed_24h >= 1:
        deviations.append(f"Multiple failed transactions ({failed_24h} failed attempts in last 24h)")
    if is_sudden_spend:
        deviations.append(spd_reason)

    return indicators, behavioural_risk_score, deviations, is_rapid_repeat, is_sudden_spend


def compute_behavioural_features_for_tx(
    tx: dict[str, Any],
    state: CustomerHistoryState | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Compute model features AND a full Phase 10 causal behavioural analysis report.

    Returns:
        (core_ml_features, behavioural_report)
    """
    ts = ensure_utc(tx["timestamp"])
    amount = float(tx["amount"])
    hour = ts.hour
    day_of_week = ts.weekday()
    is_weekend = 1 if day_of_week >= 5 else 0
    is_night_tx = 1 if (hour <= 5 or hour >= 23) else 0
    angle = 2.0 * math.pi * (hour / 24.0)

    device_info = str(tx.get("device_info") or "").strip()
    location = str(tx.get("location") or "").strip()
    ip_address = str(tx.get("ip_address") or "").strip()
    ip_prefix = extract_ip_prefix(ip_address)
    home_country = str(tx.get("home_country") or "").strip().upper()
    ip_country = str(tx.get("ip_country") or "").strip().upper()

    if not ip_country and "," in location:
        ip_country = location.split(",")[-1].strip().upper()

    payment_method = str(tx.get("payment_method") or "credit_card").strip().lower()
    device_type = infer_device_type(device_info, tx.get("device_type"))
    merchant_category = infer_merchant_category(tx.get("merchant_id"), tx.get("merchant_category"))

    has_history = state is not None and state.count > 0

    if has_history and state is not None:
        state.prune(ts)
        prior_count = state.count
        avg_amt = state.avg_amount
        std_amt = state.std_amount
        max_amt = state.max_amount
        min_amt = state.min_amount_value
        amt_ratio = amount / max(avg_amt, 1.0)
        amt_z = (amount - avg_amt) / max(std_amt, 10.0) if prior_count >= 2 else 0.0
        exceeds_max = 1 if amount > max_amt * 1.05 else 0

        rolling_stats = state.rolling_window_snapshot(ts, strict_before=True)
        tx_10m = int(rolling_stats["tx_count_last_10m"])
        tx_1h = int(rolling_stats["tx_count_last_1h"])
        tx_24h = int(rolling_stats["tx_count_last_24h"])
        spend_7d = float(rolling_stats["rolling_7d_spend"] or 0.0)
        spend_30d = float(rolling_stats["rolling_30d_spend"] or 0.0)
        rolling_7d_avg = rolling_stats["rolling_7d_avg_amount"] or avg_amt
        rolling_30d_avg = rolling_stats["rolling_30d_avg_amount"] or avg_amt

        amt_vs_rolling_7d_ratio = amount / max(float(rolling_7d_avg), 1.0)
        rolling_spend_change_pct = (
            ((amount - float(rolling_30d_avg)) / max(float(rolling_30d_avg), 1.0)) * 100.0
        )

        span_anchor = state.first_timestamp or ts
        observed_30d_days = min(max((ts - span_anchor).total_seconds() / 86400.0, 1.0), 30.0)
        active_weeks_30d = max(observed_30d_days / 7.0, 1.0)
        avg_weekly_30d = spend_30d / active_weeks_30d if spend_30d > 0 else 0.0
        spending_vel_ratio = (
            (spend_7d + amount) / max(avg_weekly_30d, avg_amt, 1.0)
            if len(state.recent_tx_30d) >= 3
            else 1.0
        )

        if state.last_timestamp is not None:
            delta_hrs = max((ts - state.last_timestamp).total_seconds() / 3600.0, 0.0)
            minutes_since_last: float | None = delta_hrs * 60.0
            time_since_last = min(delta_hrs, 720.0)
        else:
            minutes_since_last = None
            time_since_last = 720.0

        is_new_device = (
            1
            if (device_info and state.known_devices and device_info not in state.known_devices)
            else 0
        )
        is_new_location = (
            1
            if (location and state.known_locations and location not in state.known_locations)
            else 0
        )
        is_new_ip = (
            1
            if (ip_prefix != "unknown" and state.known_ip_prefixes and ip_prefix not in state.known_ip_prefixes)
            else 0
        )

        typical_hr = state.typical_hour
        is_unusual_hr = (
            1
            if (prior_count >= 3 and typical_hr is not None and _circular_hour_distance(hour, typical_hr) >= 5.0)
            else 0
        )

        failed_24h = sum(1 for ft in state.recent_failed_24h if ft < ts)

        inferred_home = home_country
        if not inferred_home and state.known_locations:
            countries = [loc.split(",")[-1].strip().upper() for loc in state.known_locations if "," in loc]
            if countries:
                inferred_home = max(set(countries), key=countries.count)
        intl_mismatch = 1 if (inferred_home and ip_country and inferred_home != ip_country) else 0

        freq_day, freq_week = state.frequency_rates(ts)
        spending_patterns = state.spending_patterns_summary()
        common_devices = _ranked_keys(state.device_counts, state.known_devices)
        common_locations = _ranked_keys(state.location_counts, state.known_locations)
        typical_hours_list = state.typical_hours()

        # Adaptive robust baseline & causal sequential anomaly detection (< ts strictly)
        robust_z = state.robust_amount_zscore(amount)
        median_amt = state.median_amount
        iqr_amt = state.iqr_amount
        mad_amt = state.mad_amount
        prior_events = [ev for ev in state.recent_events_24h if ev[0] < ts]
        cutoff_30m = ts - timedelta(minutes=30)
        cutoff_60m = ts - timedelta(minutes=60)
        failed_30m_cnt = sum(1 for ev in prior_events if ev[0] >= cutoff_30m and ev[2] == "failed")
        failed_then_success_retry = bool(
            failed_30m_cnt >= 1 and str(tx.get("tx_status", "completed")).lower() != "failed"
        )
        # Strictly rising sequence of >= 3 consecutive amounts in last 24h ending at current amount
        last_two_amts = [ev[1] for ev in prior_events[-2:]]
        amount_escalation_streak = bool(
            len(last_two_amts) == 2 and last_two_amts[0] < last_two_amts[1] < amount and amount >= last_two_amts[0] * 2.0
        )
        rapid_geo_or_ip_change = False
        if prior_events:
            last_ev = prior_events[-1]
            if last_ev[0] >= cutoff_60m:
                loc_changed = bool(location and last_ev[3] and location != last_ev[3])
                ip_changed = bool(ip_prefix != "unknown" and last_ev[4] != "unknown" and ip_prefix != last_ev[4])
                rapid_geo_or_ip_change = loc_changed or ip_changed
        is_new_merchant_category = bool(
            prior_count >= 3
            and merchant_category != "unknown"
            and state.merchant_category_counts
            and merchant_category not in state.merchant_category_counts
        )
    else:
        prior_count = 0
        avg_amt = 0.0
        std_amt = 0.0
        max_amt = 0.0
        min_amt = 0.0
        amt_ratio = 1.0
        amt_z = 0.0
        robust_z = 0.0
        median_amt = None
        iqr_amt = None
        mad_amt = None
        failed_then_success_retry = False
        amount_escalation_streak = False
        rapid_geo_or_ip_change = False
        is_new_merchant_category = False
        exceeds_max = 0
        amt_vs_rolling_7d_ratio = 1.0
        rolling_spend_change_pct = None
        tx_10m = 0
        tx_1h = 0
        tx_24h = 0
        minutes_since_last = None
        time_since_last = 720.0
        is_new_device = 0
        is_new_location = 0
        is_new_ip = 0
        is_unusual_hr = 0
        failed_24h = 0
        spending_vel_ratio = 1.0
        typical_hr = None
        typical_hours_list = []
        freq_day, freq_week = None, None
        common_devices = []
        common_locations = []
        spending_patterns = {}
        rolling_stats = {
            "windows_evaluated": ["10m", "1h", "24h", "7d", "30d"],
            "tx_count_last_10m": 0,
            "tx_count_last_1h": 0,
            "tx_count_last_24h": 0,
            "tx_count_last_7d": 0,
            "tx_count_last_30d": 0,
            "rolling_7d_spend": None,
            "rolling_7d_avg_amount": None,
            "rolling_7d_max_amount": None,
            "rolling_7d_min_amount": None,
            "rolling_30d_spend": None,
            "rolling_30d_avg_amount": None,
            "rolling_30d_max_amount": None,
            "rolling_30d_min_amount": None,
        }
        intl_mismatch = 1 if (home_country and ip_country and home_country != ip_country) else 0

    explicit_failed = int(tx.get("failed_attempts_last_24h") or 0)
    failed_24h = max(failed_24h, explicit_failed)

    features: dict[str, Any] = {
        "amount": round(amount, 4),
        "tx_amount_log": round(math.log1p(max(amount, 0.0)), 6),
        "hour_of_day": hour,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_night_tx": is_night_tx,
        "hour_sin": round(math.sin(angle), 6),
        "hour_cos": round(math.cos(angle), 6),
        "has_customer_history": 1 if has_history else 0,
        "prior_tx_count": prior_count,
        "amount_vs_customer_avg_ratio": round(float(np.clip(amt_ratio, 0.0, 100.0)), 4),
        "amount_zscore_customer": round(float(np.clip(amt_z, -10.0, 25.0)), 4),
        "amount_exceeds_customer_max": exceeds_max,
        "tx_count_last_1h": tx_1h,
        "tx_count_last_24h": tx_24h,
        "time_since_last_tx_hours": round(time_since_last, 4),
        "is_new_device": is_new_device,
        "is_new_location": is_new_location,
        "is_new_ip_prefix": is_new_ip,
        "is_unusual_hour": is_unusual_hr,
        "failed_attempts_last_24h": failed_24h,
        "spending_velocity_ratio_7d_vs_30d": round(float(np.clip(spending_vel_ratio, 0.0, 30.0)), 4),
        "is_international_ip_mismatch": intl_mismatch,
        "payment_method": payment_method,
        "merchant_category": merchant_category,
        "device_type": device_type,
    }

    (
        risk_indicators,
        behavioural_risk_score,
        deviations,
        is_rapid_repeat,
        is_sudden_spend,
    ) = _evaluate_risk_indicators(
        has_history=has_history,
        state=state,
        prior_count=prior_count,
        amount=amount,
        avg_amt=avg_amt,
        amt_ratio=amt_ratio,
        amt_z=amt_z,
        exceeds_max=exceeds_max,
        amt_vs_rolling_7d_ratio=amt_vs_rolling_7d_ratio,
        rolling_spend_change_pct=rolling_spend_change_pct,
        hour=hour,
        typical_hr=typical_hr,
        is_unusual_hr=is_unusual_hr,
        is_night_tx=is_night_tx,
        device_info=device_info,
        device_type=device_type,
        is_new_device=is_new_device,
        location=location,
        is_new_location=is_new_location,
        is_new_ip=is_new_ip,
        intl_mismatch=intl_mismatch,
        tx_10m=tx_10m,
        tx_1h=tx_1h,
        tx_24h=tx_24h,
        minutes_since_last=minutes_since_last,
        spending_vel_ratio=spending_vel_ratio,
        failed_24h=failed_24h,
    )

    seq_reasons: list[str] = []
    seq_pts = 0
    if failed_then_success_retry:
        seq_reasons.append("Failed attempt(s) within 30m followed by retry transaction")
        seq_pts += 12
    if amount_escalation_streak:
        seq_reasons.append("Escalating transaction amount sequence (3+ rising amounts in 24h)")
        seq_pts += 10
    if rapid_geo_or_ip_change:
        seq_reasons.append("Rapid location or IP prefix change within 60m")
        seq_pts += 12
    if is_new_merchant_category:
        seq_reasons.append(f"Unseen merchant category ({merchant_category})")
        seq_pts += 5
    if has_history and seq_reasons:
        risk_indicators["sequential_anomaly_pattern"] = _make_indicator(
            available=True,
            triggered=True,
            severity="high" if seq_pts >= 18 else "medium",
            score_contribution=min(seq_pts, 20),
            metric_value={
                "failed_then_success_retry": failed_then_success_retry,
                "amount_escalation_streak": amount_escalation_streak,
                "rapid_geo_or_ip_change": rapid_geo_or_ip_change,
                "is_new_merchant_category": is_new_merchant_category,
            },
            baseline_value=None,
            reason="; ".join(seq_reasons),
        )
        behavioural_risk_score = int(min(behavioural_risk_score + min(seq_pts, 18), 100))
        for sr in seq_reasons:
            if sr not in deviations:
                deviations.append(sr)
    else:
        risk_indicators["sequential_anomaly_pattern"] = _make_indicator(
            available=has_history,
            triggered=False,
            severity="none",
            score_contribution=0,
            metric_value=None,
            baseline_value=None,
            reason=None,
        )

    extended_features: dict[str, Any] = {
        **features,
        "customer_avg_amount_prior": round(avg_amt, 4),
        "customer_median_amount_prior": round(median_amt, 4) if median_amt is not None else 0.0,
        "customer_iqr_amount_prior": round(iqr_amt, 4) if iqr_amt is not None else 0.0,
        "customer_mad_amount_prior": round(mad_amt, 4) if mad_amt is not None else 0.0,
        "amount_robust_zscore_mad": round(robust_z, 4),
        "failed_then_success_retry": 1 if failed_then_success_retry else 0,
        "amount_escalation_streak": 1 if amount_escalation_streak else 0,
        "rapid_geo_or_ip_change": 1 if rapid_geo_or_ip_change else 0,
        "is_new_merchant_category": 1 if is_new_merchant_category else 0,
        "customer_min_amount_prior": round(min_amt, 4),
        "customer_max_amount_prior": round(max_amt, 4),
        "customer_std_amount_prior": round(std_amt, 4),
        "customer_tx_frequency_per_day": float(freq_day or 0.0),
        "rolling_7d_tx_count": int(rolling_stats["tx_count_last_7d"]),
        "rolling_7d_spend": float(rolling_stats["rolling_7d_spend"] or 0.0),
        "rolling_7d_avg_amount": float(rolling_stats["rolling_7d_avg_amount"] or 0.0),
        "rolling_7d_min_amount": float(rolling_stats["rolling_7d_min_amount"] or 0.0),
        "rolling_7d_max_amount": float(rolling_stats["rolling_7d_max_amount"] or 0.0),
        "rolling_30d_tx_count": int(rolling_stats["tx_count_last_30d"]),
        "rolling_30d_spend": float(rolling_stats["rolling_30d_spend"] or 0.0),
        "rolling_30d_avg_amount": float(rolling_stats["rolling_30d_avg_amount"] or 0.0),
        "rolling_30d_min_amount": float(rolling_stats["rolling_30d_min_amount"] or 0.0),
        "rolling_30d_max_amount": float(rolling_stats["rolling_30d_max_amount"] or 0.0),
        "tx_count_last_10m": tx_10m,
        "minutes_since_last_tx": round(minutes_since_last, 2) if minutes_since_last is not None else 43200.0,
        "amount_vs_rolling_7d_avg_ratio": round(float(np.clip(amt_vs_rolling_7d_ratio, 0.0, 100.0)), 4),
        "historical_spending_deviation_pct": (
            round(rolling_spend_change_pct, 2) if rolling_spend_change_pct is not None else 0.0
        ),
        "weekend_tx_ratio_prior": round(state.weekend_tx_ratio, 4) if (has_history and state is not None) else 0.0,
        "night_tx_ratio_prior": round(state.night_tx_ratio, 4) if (has_history and state is not None) else 0.0,
        "is_rapid_repeat": 1 if is_rapid_repeat else 0,
        "is_sudden_spending_change": 1 if is_sudden_spend else 0,
        "behavioural_risk_score": behavioural_risk_score,
    }

    behavioural_report: dict[str, Any] = {
        "behavioural_analysis_available": has_history,
        "status": "AVAILABLE" if has_history else "UNAVAILABLE_NO_HISTORY",
        "history_status": _history_sufficiency_label(prior_count),
        "insufficient_history": not has_history,
        "baseline_reliable": prior_count >= 3,
        "message": (
            f"Compared against {prior_count} prior historical transactions."
            if has_history
            else "Behavioural analysis unavailable: no prior transaction history found for this customer. Baseline deviations are not fabricated."
        ),
        "behavioural_risk_score": behavioural_risk_score,
        "baseline": {
            "prior_tx_count": prior_count,
            "avg_amount": round(avg_amt, 2) if has_history else None,
            "max_amount": round(max_amt, 2) if has_history else None,
            "min_amount": round(min_amt, 2) if has_history else None,
            "std_amount": round(std_amt, 2) if has_history else None,
            "median_amount": round(median_amt, 2) if median_amt is not None else None,
            "iqr_amount": round(iqr_amt, 2) if iqr_amt is not None else None,
            "mad_amount": round(mad_amt, 2) if mad_amt is not None else None,
            "tx_frequency_per_day": freq_day,
            "tx_frequency_per_week": freq_week,
            "typical_hour_utc": round(typical_hr, 1) if typical_hr is not None else None,
            "typical_hours_utc": typical_hours_list,
            "known_devices": common_devices,
            "known_locations": common_locations,
        },
        "rolling_stats": rolling_stats,
        "spending_patterns": spending_patterns,
        "current_signals": {
            "amount_vs_avg_ratio": round(amt_ratio, 2) if has_history else None,
            "amount_vs_rolling_7d_avg_ratio": round(amt_vs_rolling_7d_ratio, 2) if has_history else None,
            "amount_zscore_customer": round(amt_z, 2) if has_history else None,
            "amount_robust_zscore_mad": round(robust_z, 2) if has_history else None,
            "failed_then_success_retry": failed_then_success_retry if has_history else None,
            "amount_escalation_streak": amount_escalation_streak if has_history else None,
            "rapid_geo_or_ip_change": rapid_geo_or_ip_change if has_history else None,
            "is_new_merchant_category": is_new_merchant_category if has_history else None,
            "historical_spending_deviation_pct": (
                round(rolling_spend_change_pct, 2)
                if (has_history and rolling_spend_change_pct is not None)
                else None
            ),
            "tx_count_last_10m": tx_10m,
            "tx_count_last_1h": tx_1h,
            "tx_count_last_24h": tx_24h,
            "minutes_since_last_tx": (
                round(minutes_since_last, 2) if (has_history and minutes_since_last is not None) else None
            ),
            "recent_tx_velocity_24h_per_hour": round(tx_24h / 24.0, 4),
            "is_new_device": bool(is_new_device) if has_history else None,
            "is_new_location": bool(is_new_location) if has_history else None,
            "is_new_ip_prefix": bool(is_new_ip) if has_history else None,
            "is_unusual_hour": bool(is_unusual_hr) if has_history else None,
            "is_rapid_repeat": bool(is_rapid_repeat) if has_history else None,
            "is_sudden_spending_change": bool(is_sudden_spend) if has_history else None,
            "is_international_ip_mismatch": bool(intl_mismatch),
            "failed_attempts_last_24h": failed_24h,
            "spending_velocity_ratio": round(spending_vel_ratio, 2) if has_history else None,
        },
        "risk_indicators": risk_indicators,
        "detected_deviations": deviations,
        "extended_features": extended_features,
    }

    return features, behavioural_report


def extract_causal_behavioural_features(
    df: pd.DataFrame,
    *,
    include_extended_features: bool = False,
) -> pd.DataFrame:
    """
    Extract strictly causal behavioural features from a chronologically sorted DataFrame.
    Each row only sees strictly earlier rows for the same `customer_id`, then updates state.
    """
    ordered = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    customer_states: dict[str, CustomerHistoryState] = {}
    feature_rows: list[dict[str, Any]] = []

    for row in ordered.to_dict(orient="records"):
        cid = str(row["customer_id"])
        state = customer_states.get(cid)
        feats, report = compute_behavioural_features_for_tx(row, state)
        feature_rows.append(
            report["extended_features"] if include_extended_features else feats
        )

        # Update causal state ONLY AFTER computing features for current row
        if state is None:
            state = CustomerHistoryState()
            customer_states[cid] = state
        m_cat = infer_merchant_category(row.get("merchant_id"), row.get("merchant_category"))
        p_method = row.get("payment_method")
        state.update(
            timestamp=row["timestamp"],
            amount=float(row["amount"]),
            device_info=row.get("device_info"),
            location=row.get("location"),
            ip_address=row.get("ip_address"),
            tx_status=str(row.get("tx_status", "completed")),
            merchant_category=m_cat if m_cat != "unknown" else None,
            payment_method=str(p_method).strip().lower() if p_method else None,
        )

    feat_df = pd.DataFrame(feature_rows, index=ordered.index)
    # Preserve original target/id columns needed downstream
    for keep_col in ("transaction_id", "customer_id", "timestamp", "is_fraud", "fraud_pattern", "dataset_source"):
        if keep_col in ordered.columns:
            feat_df[keep_col] = ordered[keep_col]
    return feat_df


def generate_behavioural_feature_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate the complete Phase 10 causal behavioural feature table (core + rolling stats,
    frequency, timing, spending patterns, velocity, deviation, and behavioural risk score).
    """
    return extract_causal_behavioural_features(df, include_extended_features=True)


class CustomerBehaviouralEngine:
    """Reusable Customer Behavioural Analysis Engine orchestrating profiling, features, and risk signals."""

    def build_profile(
        self,
        history_records: list[dict[str, Any]],
        customer_id: str | None = None,
        reference_ts: datetime | None = None,
    ) -> dict[str, Any]:
        """Compute historical profile metrics, rolling windows, and spending patterns."""
        return compute_customer_behaviour_profile(
            history_records=history_records,
            customer_id=customer_id,
            reference_ts=reference_ts,
        )

    def evaluate_transaction(
        self,
        transaction: dict[str, Any],
        customer_history: list[dict[str, Any]] | None = None,
        history_state: CustomerHistoryState | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Evaluate a candidate transaction strictly against prior history (< tx.timestamp).
        Prevents data leakage even if a broader history list is passed.
        """
        tx_ts = ensure_utc(transaction["timestamp"])
        state = history_state
        if state is None and customer_history:
            strict_prior = [
                rec for rec in customer_history if ensure_utc(rec["timestamp"]) < tx_ts
            ]
            if strict_prior:
                state = build_state_from_history(strict_prior)
        return compute_behavioural_features_for_tx(transaction, state)

    def generate_features_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run leak-free causal feature generation over a transaction dataframe."""
        return generate_behavioural_feature_pipeline(df)
