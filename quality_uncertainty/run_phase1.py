from __future__ import annotations

from .config import QualityAuditConfig
from .generate_review_clips import generate_review
from .run_gap_experiment import run_gap_experiment
from .run_quality_audit import run_quality_audit


if __name__ == "__main__":
    config = QualityAuditConfig()
    run_gap_experiment(config)
    run_quality_audit(config)
    generate_review(config, render=True)

