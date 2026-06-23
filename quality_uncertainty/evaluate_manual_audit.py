from __future__ import annotations

import json

import pandas as pd

from .config import QualityAuditConfig
from .generate_review_clips import LABELS


LOW_QUALITY_LABELS = set(LABELS) - {"good", "uncertain"}


def evaluate_manual_audit(cfg: QualityAuditConfig) -> dict:
    manifest_path = cfg.output_dir / "review_manifest.csv"
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    labels = manifest["manual_label"].astype(str).str.strip()
    invalid = sorted(set(labels) - set(LABELS) - {""})
    if invalid:
        raise ValueError(f"Invalid manual labels: {invalid}")

    labeled = manifest[labels != ""].copy()
    labeled["manual_label"] = labels[labels != ""]
    counts = labeled.groupby("sample_group").size().to_dict()
    required = {
        "high_score_normal": 100,
        "random_normal": 50,
        "high_score_abnormal": 50,
    }
    complete = all(counts.get(group, 0) >= count for group, count in required.items())

    rates = {}
    for group, rows in labeled.groupby("sample_group"):
        usable = rows[rows["manual_label"] != "uncertain"]
        rates[group] = {
            "labeled": int(len(rows)),
            "usable": int(len(usable)),
            "low_quality_rate": (
                float(usable["manual_label"].isin(LOW_QUALITY_LABELS).mean())
                if len(usable)
                else None
            ),
        }

    high_rate = rates.get("high_score_normal", {}).get("low_quality_rate")
    random_rate = rates.get("random_normal", {}).get("low_quality_rate")
    prevalence_gap = (
        float(high_rate - random_rate)
        if high_rate is not None and random_rate is not None
        else None
    )
    audit_summary_path = cfg.output_dir / "quality_audit_summary.json"
    automatic = json.loads(audit_summary_path.read_text(encoding="utf-8"))
    manual_gate = bool(
        complete and prevalence_gap is not None and prevalence_gap >= 0.20
    )
    result = {
        "complete": complete,
        "labeled_counts": counts,
        "group_quality_rates": rates,
        "high_vs_random_normal_prevalence_gap": prevalence_gap,
        "manual_gate_passed": manual_gate,
        "automatic_gate_passed": bool(automatic["automatic_gate_passed"]),
        "phase2_allowed": bool(
            automatic["automatic_gate_passed"] and manual_gate
        ),
    }
    output_path = cfg.output_dir / "manual_audit_summary.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    evaluate_manual_audit(QualityAuditConfig())
