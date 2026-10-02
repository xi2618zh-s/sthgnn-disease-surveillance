import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from privacy_safe_sthgnn import PrivacySafeSTHGNN, make_synthetic_batch  # noqa: E402


class SyntheticForwardTest(unittest.TestCase):
    def test_forward_is_finite_and_non_negative(self):
        torch.manual_seed(11)
        batch = make_synthetic_batch(seed=11, batch_size=2, time_steps=5)
        model = PrivacySafeSTHGNN(
            input_dims=batch.input_dims,
            metadata=batch.metadata,
            daily_width=batch.daily_area_features.shape[-1],
            hidden_dim=16,
            graph_heads=2,
            temporal_heads=4,
            dropout=0.0,
        ).eval()
        with torch.no_grad():
            output = model(
                batch.node_features,
                batch.hetero_edges,
                batch.daily_area_features,
                batch.area_edges,
            )
        self.assertEqual(tuple(output.shape), (2, 4))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue((output >= 0).all())


if __name__ == "__main__":
    unittest.main()
