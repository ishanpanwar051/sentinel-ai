# High-Risk Transaction Escalation SOP (Simulation Only)

## Trigger Conditions
- Calibrated fraud probability meets or exceeds the active decision threshold, OR composite risk score is 70–100 (`High Risk`).
- Multiple independent anomalies align (e.g., unusual amount vs baseline, unfamiliar device, cross-border IP mismatch, or rapid burst velocity).

## Required Analyst Steps
1. Verify transaction details against the customer's prior historical baseline (`avg_amount`, `max_amount`, `typical_hour_utc`, known devices/locations).
2. Review top positive and negative SHAP feature contributions; treat SHAP values as model-behavior evidence, not standalone proof of intent.
3. Check for model disagreement between champion and shadow models. High disagreement (`>= 0.25`) warrants extra manual scrutiny.
4. Record a disposition (`approved_genuine`, `escalated`, `dismissed`, or `simulated_blocked`) with clear analyst notes.
5. Simulated blocking requires explicit human confirmation (`confirm_human_approval=true`). Never execute automated live payment blocks.
