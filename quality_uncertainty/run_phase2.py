from __future__ import annotations

from .config import QualityAuditConfig
from .evaluate_q_calibration import evaluate
from .generate_synthetic_q_data import generate
from .train_q import train


if __name__ == "__main__":
    config = QualityAuditConfig()
    generate(config)
    train(config, epochs=50, patience=8, batch_size=64)
    evaluate(config)
