"""
Lightweight evidence-grounded Fraud Investigation Assistant (zero vector-DB / local LLM bloat).

Implements a deterministic multi-step investigation state graph:
  gather_tx -> gather_history -> gather_graph -> retrieve_policies -> synthesize_report

Separates Observed Facts, Matched Policies, Hypotheses, and Recommended Next Steps.
Never invents transaction values and never executes autonomous blocking.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.database.repositories import TransactionRepository
from backend.app.models.entities import FraudPrediction, Transaction
from backend.app.services.audit_service import record_audit_log
from backend.app.services.behavioural_service import get_customer_behaviour_profile_for_api
from ml.graph.service import graph_service

POLICIES_DIR = Path(__file__).resolve().parent.parent.parent.parent / "docs" / "policies"


def _load_policy_corpus(policies_dir: Path | None = None) -> list[dict[str, str]]:
    target = policies_dir or POLICIES_DIR
    if not target.exists():
        return []
    docs: list[dict[str, str]] = []
    for fp in sorted(target.glob("*.md")):
        text = fp.read_text(encoding="utf-8").strip()
        if not text:
            continue
        title = text.splitlines()[0].lstrip("# ").strip()
        docs.append({"filename": fp.name, "title": title, "content": text})
    return docs


def retrieve_relevant_policies(
    query_text: str,
    *,
    top_k: int = 2,
    policies_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """TF-IDF cosine retrieval over local fraud investigation SOP markdown documents."""
    corpus = _load_policy_corpus(policies_dir)
    if not corpus or not query_text.strip():
        return []

    texts = [d["content"] for d in corpus]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    mat = vec.fit_transform(texts + [query_text])
    sims = cosine_similarity(mat[-1], mat[:-1]).ravel()

    ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)[:top_k]
    hits: list[dict[str, Any]] = []
    for idx, score in ranked:
        if score <= 0.01:
            continue
        doc = corpus[idx]
        snippet_lines = [ln.strip() for ln in doc["content"].splitlines() if ln.strip() and not ln.startswith("#")]
        hits.append(
            {
                "source_file": f"docs/policies/{doc['filename']}",
                "title": doc["title"],
                "relevance_score": round(float(score), 4),
                "excerpt": " ".join(snippet_lines[:3])[:360],
            }
        )
    return hits


async def run_investigation_assistant(
    db: AsyncSession,
    *,
    transaction_id: str,
    actor_email: str,
    actor_role: str,
    user_id: int | None = None,
    client_ip: str | None = None,
) -> dict[str, Any]:
    """Build a cited, strictly factual investigation brief for one persisted transaction."""
    # Node 1: gather_tx
    tx = await TransactionRepository(db).get_by_transaction_id(transaction_id)
    if tx is None or tx.prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transaction '{transaction_id}' not found or has no prediction.",
        )
    pred = tx.prediction

    # Node 2: gather_history (strictly causal prior to tx.timestamp)
    history_profile = await get_customer_behaviour_profile_for_api(
        db, tx.customer_code, as_of=tx.timestamp
    )

    # Node 3: gather_graph (excluding target tx to avoid self-leakage)
    rows = (
        await db.execute(
            select(Transaction, FraudPrediction)
            .outerjoin(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
            .order_by(desc(Transaction.timestamp))
            .limit(1000)
        )
    ).all()
    graph_txs = [
        {
            "transaction_id": t.transaction_id,
            "customer_id": t.customer_code,
            "timestamp": t.timestamp,
            "amount": t.amount,
            "merchant_id": t.merchant_id,
            "payment_method": t.payment_method,
            "device_info": t.device_info,
            "ip_address": t.ip_address,
            "is_fraud_predicted": bool(p.is_fraud_predicted) if p else False,
            "risk_score": int(p.risk_score) if p else 0,
        }
        for t, p in rows
    ]
    graph_report = graph_service.entity_report(
        graph_txs, tx.customer_code, exclude_transaction_id=tx.transaction_id
    )

    # Node 4: retrieve_policies via TF-IDF RAG
    policy_query = " ".join(
        [
            pred.risk_category,
            " ".join(pred.risk_factors or []),
            "shared device ip network" if graph_report.get("indicators") else "",
            "human approval simulated block" if pred.risk_score >= 30 else "",
        ]
    )
    matched_policies = retrieve_relevant_policies(policy_query, top_k=2)

    # Node 5: synthesize_report (deterministic separation of facts vs hypotheses)
    observed_facts: list[dict[str, str]] = [
        {
            "source": "transactions",
            "fact": (
                f"Transaction {tx.transaction_id} for customer {tx.customer_code}: "
                f"${tx.amount:,.2f} via {tx.payment_method} at merchant {tx.merchant_id} "
                f"({tx.location or 'unknown location'}, device={tx.device_info or 'unknown'}, ip={tx.ip_address or 'unknown'})."
            ),
        },
        {
            "source": "fraud_predictions",
            "fact": (
                f"Model {pred.model_name} ({pred.model_version}) produced calibrated fraud probability "
                f"{pred.fraud_probability:.2%}, anomaly score {pred.anomaly_score:.3f}, "
                f"composite risk score {pred.risk_score}/100 ({pred.risk_category}), "
                f"and confidence {pred.prediction_confidence:.2%}."
            ),
        },
    ]
    if pred.shap_explanation and pred.shap_explanation.get("top_risk_factors"):
        top_names = [
            f"{f['label']} ({f['shap_value']:+.3f})"
            for f in pred.shap_explanation["top_risk_factors"][:4]
        ]
        observed_facts.append(
            {
                "source": "shap_explanation",
                "fact": f"Top SHAP model attributions: {', '.join(top_names)}.",
            }
        )
    if history_profile.get("behavioural_analysis_available"):
        observed_facts.append(
            {
                "source": "customer_behaviour_prior",
                "fact": (
                    f"Prior causal history ({history_profile['tx_count']} tx): "
                    f"avg=${history_profile['avg_amount']}, max=${history_profile['max_amount']}, "
                    f"typical_hour_utc={history_profile['typical_hour_utc']}."
                ),
            }
        )
    else:
        observed_facts.append(
            {
                "source": "customer_behaviour_prior",
                "fact": "No prior causal customer history exists before this transaction (cold start).",
            }
        )
    if graph_report.get("indicators"):
        observed_facts.append(
            {
                "source": "entity_graph",
                "fact": "Advisory graph signals: " + " ".join(graph_report["indicators"]),
            }
        )

    hypotheses: list[str] = []
    beh_sigs = (pred.behavioural_analysis or {}).get("current_signals") or {}
    if beh_sigs.get("is_new_device") and beh_sigs.get("is_new_location"):
        hypotheses.append("Possible account takeover or unauthorized new-session access (unfamiliar device and location observed together).")
    if beh_sigs.get("failed_then_success_retry"):
        hypotheses.append("Possible credential/card testing followed by authorization retry.")
    if graph_report.get("shared_device_customers") or graph_report.get("shared_ip_customers"):
        hypotheses.append("Shared device/IP link may indicate household/corporate NAT usage OR coordinated multi-account activity — manual verification required.")
    if not hypotheses:
        hypotheses.append(
            "No compound attack pattern confirmed from stored evidence alone; rely on standard alert review criteria."
        )

    if pred.risk_score >= 70 or pred.is_fraud_predicted:
        next_step = (
            "Escalate for senior analyst verification and contact confirmation. "
            "If confirmed unauthorized, apply `simulated_blocked` with explicit `confirm_human_approval=true`."
        )
    elif pred.risk_score >= 30:
        next_step = "Hold in analyst review queue; validate device/location familiarity and recent transaction cadence before disposition."
    else:
        next_step = "Routine monitoring; no escalated intervention indicated by current stored evidence."

    workflow_trace = [
        "gather_tx",
        "gather_history",
        "gather_graph",
        "retrieve_policies",
        "synthesize_report",
    ]
    report = {
        "transaction_id": tx.transaction_id,
        "customer_id": tx.customer_code,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "orchestrator": "deterministic_state_graph_tfidf_rag",
        "workflow_trace": workflow_trace,
        "is_synthetic_demo": bool(tx.is_synthetic_demo),
        "auto_block_executed": False,
        "requires_human_approval": True,
        "observed_facts": observed_facts,
        "hypotheses": hypotheses,
        "matched_policies": matched_policies,
        "graph_summary": {
            "graph_risk_score": graph_report.get("graph_risk_score", 0),
            "shared_device_customers": graph_report.get("shared_device_customers", []),
            "shared_ip_customers": graph_report.get("shared_ip_customers", []),
            "auto_labeled_fraud": False,
        },
        "recommended_next_step": next_step,
        "summary_markdown": (
            f"### Investigation Brief — `{tx.transaction_id}`\n"
            f"**Risk:** {pred.risk_score}/100 ({pred.risk_category}) · **Calibrated Prob:** {pred.fraud_probability:.2%}\n\n"
            "**Observed Facts (cited):**\n"
            + "\n".join(f"- [{f['source']}] {f['fact']}" for f in observed_facts)
            + "\n\n**Hypotheses (not confirmed facts):**\n"
            + "\n".join(f"- {h}" for h in hypotheses)
            + "\n\n**Recommended Next Step (human approval mandatory):**\n"
            + f"- {next_step}"
        ),
    }

    await record_audit_log(
        db,
        actor_email=actor_email,
        actor_role=actor_role,
        user_id=user_id,
        action="ASSISTANT_INVESTIGATION_BRIEF",
        resource_type="transaction",
        resource_id=tx.transaction_id,
        details={"risk_score": pred.risk_score, "matched_policies": [p["source_file"] for p in matched_policies]},
        ip_address=client_ip,
    )
    await db.commit()
    return report
