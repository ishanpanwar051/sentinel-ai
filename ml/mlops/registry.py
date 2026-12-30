"""MLflow Experiment Tracking, Model Registry, Versioning, Approval & Rollback Service."""

from __future__ import annotations

import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from ml.config import MLConfig
from ml.mlops.integrity import verify_bundle_manifest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


class MLflowRegistryService:
    """Manages MLflow experiments, run comparisons, registered model versions, aliases, and bundle rollback."""

    def __init__(
        self,
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
        registered_model_name: str | None = None,
        models_dir: Path | None = None,
    ) -> None:
        cfg = MLConfig()
        self.tracking_uri = tracking_uri or cfg.mlflow_tracking_uri
        self.experiment_name = experiment_name or cfg.mlflow_experiment_name
        self.registered_model_name = registered_model_name or cfg.registered_model_name
        self.models_dir = models_dir or cfg.models_dir

    def _client(self) -> Any:
        import mlflow

        return mlflow.tracking.MlflowClient(tracking_uri=self.tracking_uri)

    @staticmethod
    def _iso_from_ms(ms: int | None) -> str | None:
        if not ms:
            return None
        return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()

    def list_experiment_runs(self, limit: int = 30) -> dict[str, Any]:
        """Fetch real MLflow runs, parameters, metrics, and artifact URIs for comparison."""
        client = self._client()
        exp = client.get_experiment_by_name(self.experiment_name)
        if exp is None:
            return {
                "experiment_id": None,
                "experiment_name": self.experiment_name,
                "tracking_uri": self.tracking_uri,
                "runs": [],
            }

        raw_runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["attributes.start_time DESC"],
            max_results=limit,
        )
        formatted_runs: list[dict[str, Any]] = []
        for r in raw_runs:
            start_ms = r.info.start_time
            end_ms = r.info.end_time
            dur_sec = (
                round((end_ms - start_ms) / 1000.0, 3)
                if start_ms is not None and end_ms is not None
                else None
            )
            tags = {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")}
            formatted_runs.append(
                {
                    "run_id": r.info.run_id,
                    "run_name": r.info.run_name or r.info.run_id[:8],
                    "status": r.info.status,
                    "start_time": self._iso_from_ms(start_ms),
                    "end_time": self._iso_from_ms(end_ms),
                    "duration_seconds": dur_sec,
                    "params": dict(r.data.params),
                    "metrics": {k: round(float(v), 5) for k, v in r.data.metrics.items()},
                    "tags": tags,
                    "artifact_uri": r.info.artifact_uri,
                }
            )

        return {
            "experiment_id": exp.experiment_id,
            "experiment_name": exp.name,
            "tracking_uri": self.tracking_uri,
            "runs": formatted_runs,
        }

    def compare_runs(self, run_ids: list[str] | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Return runs ordered by primary evaluation metric (PR-AUC descending)."""
        runs = self.list_experiment_runs(limit=limit)["runs"]
        if run_ids:
            run_set = set(run_ids)
            runs = [r for r in runs if r["run_id"] in run_set]
        runs.sort(
            key=lambda r: float(
                r["metrics"].get("calibrated_test_pr_auc")
                or r["metrics"].get("test_pr_auc")
                or r["metrics"].get("pr_auc")
                or 0.0
            ),
            reverse=True,
        )
        return runs

    def list_registered_versions(self) -> list[dict[str, Any]]:
        """Query all registered versions in MLflow Model Registry along with aliases and metrics."""
        client = self._client()
        try:
            reg_model = client.get_registered_model(self.registered_model_name)
        except Exception:
            return []

        alias_by_version: dict[str, list[str]] = {}
        for alias_name, ver_str in (getattr(reg_model, "aliases", None) or {}).items():
            alias_by_version.setdefault(str(ver_str), []).append(str(alias_name))

        versions = client.search_model_versions(f"name='{self.registered_model_name}'")
        out: list[dict[str, Any]] = []
        for mv in sorted(versions, key=lambda v: int(v.version), reverse=True):
            run_metrics: dict[str, float] = {}
            run_params: dict[str, str] = {}
            if mv.run_id:
                try:
                    run_obj = client.get_run(mv.run_id)
                    run_metrics = {k: round(float(v), 5) for k, v in run_obj.data.metrics.items()}
                    run_params = dict(run_obj.data.params)
                except Exception:
                    pass
            ver_str = str(mv.version)
            out.append(
                {
                    "registered_model_name": self.registered_model_name,
                    "version": ver_str,
                    "run_id": mv.run_id,
                    "status": mv.status,
                    "aliases": sorted(alias_by_version.get(ver_str, [])),
                    "tags": dict(mv.tags or {}),
                    "description": mv.description,
                    "source": mv.source,
                    "created_at": self._iso_from_ms(mv.creation_timestamp),
                    "updated_at": self._iso_from_ms(mv.last_updated_timestamp),
                    "metrics": run_metrics,
                    "params": run_params,
                }
            )
        return out

    def sync_version_governance(
        self,
        *,
        run_id: str | None,
        approval_status: str,
        actor_email: str,
        alias: str | None = None,
        demote_previous_alias: str | None = None,
        extra_tags: dict[str, str] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Update MLflow Model Registry version aliases & tags on promotion/approval/rollback."""
        client = self._client()
        now_iso = datetime.now(timezone.utc).isoformat()
        versions = self.list_registered_versions()
        target_mv = None
        if run_id:
            target_mv = next((v for v in versions if v["run_id"] == run_id), None)

        if target_mv is None:
            return {
                "synced": False,
                "reason": (
                    f"No matching MLflow ModelVersion found for run_id='{run_id}'."
                    if run_id
                    else "Missing run_id; refusing to tag an arbitrary registered version."
                ),
            }

        ver_str = str(target_mv["version"])
        prev_champion_ver: str | None = None
        if alias:
            try:
                cur_alias_mv = client.get_model_version_by_alias(self.registered_model_name, alias)
                if str(cur_alias_mv.version) != ver_str:
                    prev_champion_ver = str(cur_alias_mv.version)
            except Exception:
                prev_champion_ver = None

            if prev_champion_ver and demote_previous_alias:
                client.set_registered_model_alias(
                    self.registered_model_name, demote_previous_alias, prev_champion_ver
                )
                client.set_model_version_tag(
                    self.registered_model_name,
                    prev_champion_ver,
                    "approval_status",
                    demote_previous_alias,
                )

            client.set_registered_model_alias(self.registered_model_name, alias, ver_str)

        tag_updates = {
            "approval_status": approval_status,
            "reviewed_by": actor_email,
            "reviewed_at": now_iso,
        }
        if notes:
            tag_updates["review_notes"] = str(notes)[:250]
        if extra_tags:
            tag_updates.update({k: str(v)[:250] for k, v in extra_tags.items()})

        for tk, tv in tag_updates.items():
            client.set_model_version_tag(self.registered_model_name, ver_str, tk, tv)

        if target_mv.get("run_id"):
            try:
                client.set_tag(target_mv["run_id"], "approval_status", approval_status)
                client.set_tag(target_mv["run_id"], "reviewed_by", actor_email)
            except Exception:
                pass

        return {
            "synced": True,
            "registered_model_name": self.registered_model_name,
            "mlflow_version": ver_str,
            "previous_champion_version": prev_champion_ver,
            "alias_assigned": alias,
            "run_id": target_mv.get("run_id"),
        }

    @staticmethod
    def validate_promotion_candidate(
        test_metrics: dict[str, Any] | None,
        *,
        model_family: str = "supervised",
        min_pr_auc: float = 0.70,
        min_roc_auc: float = 0.75,
        min_recall: float = 0.65,
        max_fpr: float = 0.05,
        max_brier: float | None = 0.05,
        max_ece: float | None = 0.05,
        champion_pr_auc: float | None = None,
        max_pr_auc_regression: float = 0.02,
    ) -> tuple[bool, list[str]]:
        """Verify candidate clears strict offline quality, calibration, FPR, and champion-delta gates."""
        reasons: list[str] = []
        if not test_metrics:
            return False, ["Missing held-out test metrics."]
        pr_auc = float(test_metrics.get("pr_auc") or 0.0)
        roc_auc = float(test_metrics.get("roc_auc") or 0.0)
        recall = float(test_metrics.get("recall") or 0.0)
        fpr = test_metrics.get("false_positive_rate")
        brier = test_metrics.get("brier_score")
        ece = test_metrics.get("ece")

        if pr_auc < min_pr_auc:
            reasons.append(f"PR-AUC ({pr_auc:.3f}) below minimum gate ({min_pr_auc:.2f}).")
        if roc_auc < min_roc_auc:
            reasons.append(f"ROC-AUC ({roc_auc:.3f}) below minimum gate ({min_roc_auc:.2f}).")
        if model_family == "supervised" and recall < min_recall:
            reasons.append(f"Recall ({recall:.3f}) below minimum gate ({min_recall:.2f}).")
        if fpr is not None and model_family == "supervised" and float(fpr) > max_fpr:
            reasons.append(f"FPR ({float(fpr):.4f}) exceeds maximum gate ({max_fpr:.4f}).")
        if brier is not None and max_brier is not None and float(brier) > max_brier:
            reasons.append(f"Brier score ({float(brier):.4f}) exceeds maximum gate ({max_brier:.4f}).")
        if ece is not None and max_ece is not None and float(ece) > max_ece:
            reasons.append(f"ECE ({float(ece):.4f}) exceeds maximum gate ({max_ece:.4f}).")
        if champion_pr_auc is not None and pr_auc < (champion_pr_auc - max_pr_auc_regression):
            reasons.append(
                f"PR-AUC ({pr_auc:.4f}) regresses > {max_pr_auc_regression:.3f} below current champion ({champion_pr_auc:.4f})."
            )
        return len(reasons) == 0, reasons

    def stage_bundle_version(
        self,
        model_version_tag: str,
        active_bundle_path: Path | None = None,
    ) -> dict[str, Any]:
        """
        Safely activate a versioned bundle on disk after SHA-256 verification and backup.
        """
        target_active = active_bundle_path or (self.models_dir / "sentinel_model_bundle.joblib")
        candidate_dir = self.models_dir / "versions" / model_version_tag
        candidate_path = candidate_dir / "sentinel_model_bundle.joblib"
        if not candidate_path.exists():
            return {
                "swapped": False,
                "reason": f"No distinct archived bundle found at '{candidate_path.as_posix()}'; retaining active bundle.",
            }

        # Verify SHA-256 integrity BEFORE pickle/joblib deserialization
        integrity = verify_bundle_manifest(
            candidate_path,
            manifest_path=candidate_dir / "manifest.json",
            allow_missing_manifest=False,
        )
        loaded = joblib.load(candidate_path)
        required = {"calibrated_model", "feature_transformer", "shap_explainer", "feature_names"}
        if not required.issubset(loaded.keys()):
            raise ValueError(f"Candidate bundle at '{candidate_path}' failed integrity validation.")

        backup_dir = self.models_dir / "versions" / ".backup"
        backup_path = backup_dir / "previous_active_bundle.joblib"
        backup_manifest = backup_dir / "manifest.json"
        if target_active.exists():
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target_active, backup_path)
            src_manifest = target_active.parent / "manifest.json"
            if src_manifest.exists():
                shutil.copy2(src_manifest, backup_manifest)

        target_active.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate_path, target_active)
        cand_manifest = candidate_dir / "manifest.json"
        if cand_manifest.exists():
            shutil.copy2(cand_manifest, target_active.parent / "manifest.json")
        return {
            "swapped": True,
            "activated_bundle_path": target_active.as_posix(),
            "source_version_path": candidate_path.as_posix(),
            "sha256": integrity["actual_sha256"],
            "backup_bundle_path": backup_path.as_posix() if backup_path.exists() else None,
        }
