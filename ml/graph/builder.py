"""Bounded typed entity-relationship graph builder using pure-Python NetworkX."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

import networkx as nx


def _ensure_utc(val: datetime | str | None) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, str):
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
    else:
        dt = val
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _node_id(kind: str, raw: str) -> str:
    cleaned = str(raw).strip()
    return f"{kind}:{cleaned}"


def build_entity_graph(
    transactions: Iterable[dict[str, Any]],
    *,
    as_of: datetime | None = None,
    exclude_transaction_id: str | None = None,
    max_transactions: int = 2000,
) -> nx.Graph:
    """
    Build a typed undirected relationship graph linking:
    customer <-> device, ip_address, merchant, payment_method.

    Strictly respects `as_of` and `exclude_transaction_id` to prevent label/target leakage.
    """
    g = nx.Graph()
    cutoff = _ensure_utc(as_of)
    count = 0

    for tx in transactions:
        if count >= max_transactions:
            break
        tx_id = str(tx.get("transaction_id") or "")
        if exclude_transaction_id and tx_id == exclude_transaction_id:
            continue
        ts = _ensure_utc(tx.get("timestamp"))
        if cutoff is not None and ts is not None and ts >= cutoff:
            continue

        cid = str(tx.get("customer_id") or tx.get("customer_code") or "").strip()
        if not cid:
            continue
        c_node = _node_id("customer", cid)
        is_flagged = bool(tx.get("is_fraud_predicted") or False)
        risk_score = int(tx.get("risk_score") or 0)
        amount = float(tx.get("amount") or 0.0)

        if not g.has_node(c_node):
            g.add_node(
                c_node,
                entity_type="customer",
                label=cid,
                tx_count=0,
                flagged_tx_count=0,
                total_amount=0.0,
                max_risk_score=0,
            )
        cd = g.nodes[c_node]
        cd["tx_count"] += 1
        cd["flagged_tx_count"] += 1 if is_flagged else 0
        cd["total_amount"] = round(cd["total_amount"] + amount, 2)
        cd["max_risk_score"] = max(cd["max_risk_score"], risk_score)

        links: list[tuple[str, str, str]] = []
        dev = str(tx.get("device_info") or "").strip()
        if dev:
            links.append(("device", dev, "USED_DEVICE"))
        ip = str(tx.get("ip_address") or "").strip()
        if ip:
            links.append(("ip", ip, "USED_IP"))
        merch = str(tx.get("merchant_id") or "").strip()
        if merch:
            links.append(("merchant", merch, "TRANSACTED_AT"))
        pm = str(tx.get("payment_method") or "").strip().lower()
        if pm:
            links.append(("payment", pm, "PAID_WITH"))

        for kind, raw_val, rel in links:
            e_node = _node_id(kind, raw_val)
            if not g.has_node(e_node):
                g.add_node(
                    e_node,
                    entity_type=kind,
                    label=raw_val,
                    tx_count=0,
                    flagged_tx_count=0,
                )
            ed = g.nodes[e_node]
            ed["tx_count"] += 1
            ed["flagged_tx_count"] += 1 if is_flagged else 0

            if g.has_edge(c_node, e_node):
                g[c_node][e_node]["weight"] += 1
                g[c_node][e_node]["flagged_count"] += 1 if is_flagged else 0
            else:
                g.add_edge(
                    c_node,
                    e_node,
                    relation=rel,
                    weight=1,
                    flagged_count=1 if is_flagged else 0,
                )
        count += 1

    g.graph["transaction_count"] = count
    return g
