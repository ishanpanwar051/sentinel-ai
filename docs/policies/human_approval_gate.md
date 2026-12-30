# Human Approval & Model Governance Gate SOP (Simulation Only)

## Decision Authority
- **Viewer:** Read-only inspection of transactions, alerts, customer profiles, graphs, and model reports.
- **Analyst:** Transaction scoring, alert review recommendations, ground-truth labeling, investigation briefs, and staging candidate models (`pending_approval`).
- **Admin:** Final approval for model promotion and rollback (`approved_active`).

## Non-Negotiable Safeguards
1. All transactions in SentinelAI remain `is_synthetic_demo=true` simulations with no live banking connections.
2. No automated system or investigation assistant may autonomously block a transaction or promote a model.
3. Model promotion requires passing offline PR-AUC, ROC-AUC, Recall, FPR, and calibration gates plus verified SHA-256 bundle integrity.
4. Every human decision is persisted in immutable `audit_logs`.
