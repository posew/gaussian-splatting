import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from utils.colmap_seeds import build_track_support
from utils.weight_map_utils import WeightMapLoader


class TrackDensificationTest(unittest.TestCase):
    def test_training_geometry_changes_densification_without_changing_rgb_weights(self):
        height, width = 112, 160
        row, bright_col, weak_col = 56, 40, 120
        train_names = ("a.png", "b.png", "c.png")
        heldout_name = "heldout.png"

        with tempfile.TemporaryDirectory() as source:
            sparse = Path(source) / "sparse" / "0"
            sparse.mkdir(parents=True)
            (sparse / "cameras.txt").write_text("1 SIMPLE_PINHOLE 160 112 120 80.5 56.5\n")

            image_lines = []
            for view, name in enumerate((*train_names, heldout_name)):
                center_x = 0.4 * view
                # Both points have depth 5, but the weak point lacks a third training observation.
                shift = 120 * center_x / 5
                observations = f"{bright_col + 0.5 - shift} {row + 0.5} 1"
                if view != 2:
                    observations += f" {weak_col + 0.5 - shift} {row + 0.5} 2"
                image_lines.extend((f"{view + 1} 1 0 0 0 {-center_x} 0 0 1 {name}", observations))
            (sparse / "images.txt").write_text("\n".join(image_lines) + "\n")

            support = build_track_support(source, train_names)
            geometry = support.mask("a", height, width, radius_px=3)
            self.assertGreater(geometry[row, bright_col], 0.3)
            self.assertGreater(geometry[row, weak_col], 0)
            self.assertLessEqual(geometry[row, weak_col], 0.25)
            self.assertFalse(support.mask(heldout_name, height, width).any())
            all_views = build_track_support(source, (*train_names, heldout_name))
            self.assertGreater(all_views.mask("a", height, width, 3)[row, weak_col], 0.3)

            rgb = torch.full((3, height, width), 0.2)
            rgb[:, row - 4:row + 5, bright_col - 4:bright_col + 5] = 1.0
            camera = SimpleNamespace(image_name="a", original_image=rgb)
            seed = np.zeros((height, width), dtype=np.uint8)
            seed[row, [bright_col, weak_col]] = 1
            appearance = np.full((height, width), 0.1, dtype=np.float32)

            # Exercise the real highlight detector with fixed appearance and legacy seeds.
            with patch("utils.colmap_seeds.build_colmap_seed_masks", return_value={"a": seed}), patch(
                "utils.weight_map_utils.compute_kmeans_ab_weight_map", return_value=appearance
            ):
                baseline = WeightMapLoader(source, method="wm_v2", wm_v2_colmap_seed_radius=3)
                treatment = WeightMapLoader(source, method="wm_v2", wm_v2_colmap_seed_radius=3,
                                            track_support=support)
                baseline_rgb = baseline.get(camera, device="cpu")
                treatment_rgb = treatment.get(camera, device="cpu")

            self.assertTrue(torch.equal(treatment_rgb, baseline_rgb))
            before = baseline.densification_map(camera, baseline_rgb)[0]
            after = treatment.densification_map(camera, treatment_rgb)[0]
            self.assertEqual(baseline_rgb[0, row, bright_col].item(), 0)
            self.assertLessEqual(before[row, bright_col].item(), 0.3)
            self.assertGreater(before[row, weak_col].item(), 0.3)
            self.assertGreater(after[row, bright_col].item(), 0.3)
            self.assertLess(after[row, weak_col].item(), 0.3)


if __name__ == "__main__":
    unittest.main()
