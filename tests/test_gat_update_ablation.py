"""Reject incompatible reference data before fitting any seed."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from epgnn.gat_update_ablation import run_seeds


class TestSeedReplication(unittest.TestCase):
    @patch("epgnn.gat_update_ablation.wf.Study")
    def test_reference_is_validated_before_initial_fitting(self, study):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference"
            features = root / "features"
            reference.mkdir()
            features.mkdir()
            feature_name = "zone_features_hourly.parquet"
            (features / feature_name).write_bytes(b"changed archive")
            manifest = {
                "config": {"device": "cpu", "rolling": {"epochs": 2}},
                "hashes": {feature_name: "different source checksum"},
            }
            (reference / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "feature archive differs"):
                run_seeds(reference, root / "output", features, "cpu", [0, 1], 1, 54)
            study.assert_not_called()
            self.assertFalse((root / "output").exists())
