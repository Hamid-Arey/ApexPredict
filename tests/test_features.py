"""Guard the temporal boundary that makes evaluation meaningful."""

import numpy as np
import pandas as pd

from apex_predict.data import load_results
from apex_predict.features import FEATURE_COLUMNS, build_training_features


def _indexed_features(features, metadata):
    aligned = features.copy()
    aligned.index = pd.MultiIndex.from_frame(metadata[["season", "round", "driver_id"]])
    return aligned.sort_index()


def test_future_outcomes_do_not_change_earlier_features(results_csv):
    original = load_results(results_csv)
    before, targets, metadata = build_training_features(original)
    changed = original.copy()
    future = (changed["season"] == 2024) & (changed["round"] >= 7)
    changed.loc[future, "position"] = 7 - changed.loc[future, "position"]
    changed.loc[future, "points"] = 0
    after, _, changed_metadata = build_training_features(changed)

    earlier = (metadata["season"] < 2024) | (
        (metadata["season"] == 2024) & (metadata["round"] < 7)
    )
    baseline = _indexed_features(before.loc[earlier], metadata.loc[earlier])
    actual = _indexed_features(after, changed_metadata).loc[baseline.index]
    pd.testing.assert_frame_equal(baseline, actual)
    assert len(before) == len(targets) == len(metadata) == len(original)
    assert set(FEATURE_COLUMNS) <= set(before.columns)
    assert np.isfinite(before[FEATURE_COLUMNS].to_numpy(dtype=float)).all()


def test_current_race_results_do_not_enter_its_own_features(results_csv):
    original = load_results(results_csv)
    before, _, metadata = build_training_features(original)
    changed = original.copy()
    race = (changed["season"] == 2024) & (changed["round"] == 5)
    changed.loc[race, "position"] = 7 - changed.loc[race, "position"]
    changed.loc[race, "points"] = 0
    after, _, changed_metadata = build_training_features(changed)

    event = (metadata["season"] == 2024) & (metadata["round"] == 5)
    baseline = _indexed_features(before.loc[event], metadata.loc[event])
    actual = _indexed_features(after, changed_metadata).loc[baseline.index]
    pd.testing.assert_frame_equal(baseline, actual)
