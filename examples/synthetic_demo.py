"""Run one privacy-safe forward pass using anonymous random data."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from privacy_safe_sthgnn import PrivacySafeSTHGNN, make_synthetic_batch  # noqa: E402


def main() -> None:
    torch.manual_seed(7)
    batch = make_synthetic_batch()
    model = PrivacySafeSTHGNN(
        input_dims=batch.input_dims,
        metadata=batch.metadata,
        daily_width=batch.daily_area_features.shape[-1],
    ).eval()
    with torch.no_grad():
        forecast = model(
            node_features=batch.node_features,
            hetero_edges=batch.hetero_edges,
            daily_area_features=batch.daily_area_features,
            area_edges=batch.area_edges,
        )
    print(f"forecast shape: {tuple(forecast.shape)}")
    print(f"finite: {bool(torch.isfinite(forecast).all())}")
    print(f"non-negative: {bool((forecast >= 0).all())}")


if __name__ == "__main__":
    main()
