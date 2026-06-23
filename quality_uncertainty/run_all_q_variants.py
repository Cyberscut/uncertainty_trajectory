from __future__ import annotations

import json

from .compare_q_variants import compare
from .config import QualityAuditConfig
from .run_q_variant import run


if __name__ == "__main__":
    for version in ("v1", "v2", "v3", "v4", "v5", "v6"):
        print(f"=== {version} seed 42 ===")
        run(version, 42, 50, 8, 64, True)
    frame = compare(QualityAuditConfig())
    seed42 = frame[frame["seed"] == 42].copy()
    new = seed42[seed42["version"] != "v1"].sort_values(
        ["micro_auc", "micro_ap"], ascending=False
    )
    finalists = ["v1"] + new.head(2)["version"].tolist()
    print(json.dumps({"three_seed_finalists": finalists}))
    for version in finalists:
        for seed in (123, 3407):
            print(f"=== {version} seed {seed} ===")
            run(version, seed, 50, 8, 64, True)
    compare(QualityAuditConfig())
