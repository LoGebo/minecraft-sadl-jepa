#!/usr/bin/env python3
"""Train frozen-representation Behavioral Cloning & Arrival Brake heads (`LatentPolicyHead`)
for both `sadl_on_v2` and `sadl_off_v2` on `data/minecraft_dynamic_v2.h5` (zero backbone updates).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from mc_sadl_jepa.live_demo import load_sadl_export_model
from mc_sadl_jepa.policy_v2 import save_policy_checkpoint, train_latent_policy_from_h5


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    all_metrics = {}
    for arm in ("sadl_on_v2", "sadl_off_v2"):
        t0 = time.perf_counter()
        model, _, _, _ = load_sadl_export_model(root / "exports_v2" / arm, root / "external" / "SADL", device=dev)
        head, metrics = train_latent_policy_from_h5(
            model, root / "data" / "minecraft_dynamic_v2.h5", device=dev, seed=3072
        )
        save_policy_checkpoint(root / "exports_v2" / arm / "policy_head.pt", head, metrics)
        all_metrics[arm] = metrics
        print(f"[train_v2_policy] {arm} ({time.perf_counter() - t0:.1f}s): {metrics}")

    out_path = root / "data" / "logs" / "v2_policy_head_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
