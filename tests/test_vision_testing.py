import pandas as pd
import pytest
from lib.test_observation import TestObservation
from lib.vision_testing import VisionTesting


class TestVisionTesting:

    @pytest.fixture()
    def testing(self, mocker, tmp_path):
        mocker.patch("lib.vision_testing.InatInferrer").side_effect = \
            lambda config: mocker.Mock(config=config)
        path = tmp_path / "train_data.csv"
        # taxon 1 has 1 training photo, taxon 2 has 2, and taxon 3 has 3
        pd.DataFrame({"photo_id": range(6), "taxon_id": [1, 2, 2, 3, 3, 3]}).to_csv(path)
        return VisionTesting(
            {"models": [{"name": "new", "training_data_path": str(path)}, {"name": "old"}]},
            label="test", data_dir=str(tmp_path), rare_below=2, common_from=3
        )

    def test_taxon_frequency(self, testing):
        frequencies = [testing.taxon_frequency(0, taxon_id) for taxon_id in [1, 2, 3, 4]]
        assert frequencies == ["rare", "medium", "common", None]

    def test_taxon_frequency_without_training_data(self, testing):
        assert testing.taxon_frequency(1, 1) is None

    def test_summary_accuracy_by_taxon_frequency(self, testing):
        # rare taxon: one right and one wrong, medium taxon: one wrong, common taxon: one right
        testing.test_observations = {}
        for index, (taxon_id, matching_index) in enumerate([(1, 0), (1, None), (2, None), (3, 0)]):
            obs = TestObservation({
                "observation_id": str(index), "taxon_id": taxon_id, "taxon_ancestry": "48460/1"
            })
            result = {
                "matching_index": matching_index, "common_ancestor_present": 0,
                "common_ancestor_accurate": 0, "common_ancestor_rank_level": 10,
                "common_ancestor_pool_size": 0, "match_nearby": 0, "results_count": 1,
                "precision": 0, "recall": 0, "f1": 0
            }
            obs.summarized_results = {0: {"vision": result}, 1: {"vision": result}}
            testing.test_observations[obs.observation_id] = obs
        testing.display_and_save_results("test")
        summary = pd.read_csv(testing.export_path("summary")).set_index("inferrer_name")
        assert summary.loc["new", "rareTop1%"] == 50
        assert summary.loc["new", "mediumTop1%"] == 0
        assert summary.loc["new", "commonTop1%"] == 100
        assert pd.isna(summary.loc["old", "rareTop1%"])
        assert summary.loc["old", "top1%"] == summary.loc["new", "top1%"]
