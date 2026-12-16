"""Checks for the fixed-baseline comparison, without a GPU."""
import pandas as pd
import pytest

from src.experiments.compare_splits import local_splits, summarize


def test_mae_uses_only_valid_rows_and_weights_each_row_equally():
    pred = pd.DataFrame({"valid": [True, True, True, False],
                         "measured_dbm": [-90, -90, -90, -90],
                         "predicted_dbm": [-91, -89, -97, -150],
                         "earfcn": [1700, 1700, 6250, 6250]})
    assert summarize("test", pred) == dict(strategy="test", eligible=4, scored=3, mae_db=3)
    with pytest.raises(ValueError, match="No valid"):
        summarize("test", pred.loc[~pred.valid])


def test_partitions_keep_outer_sealed_and_hybrid_filters_spatial_validation():
    scanner = pd.DataFrame([
        (i, i * 20, x + 1, y + 1, 1700)
        for i, (x, y) in enumerate((x, y) for x in range(-900, 900, 75)
                                   for y in range(-900, 900, 75))
    ], columns=["measurement_id", "time", "local_x", "local_y", "channel_number"])
    cfg = {"rf": {"earfcns": [1700]}}
    (_, spatial, _), (_, road, road_audit), (_, hybrid, audit) = local_splits(scanner, cfg)
    for table in (road, hybrid):
        assert (table.split == "outer_holdout").equals(spatial.split == "outer_holdout")
    assert road_audit["shared_corridors_fit_val"] == audit["shared_corridors_fit_val"] == 0
    assert (hybrid.split == "fit").equals(spatial.split == "fit")
    assert (hybrid.split == "val").any()
    assert spatial.loc[hybrid.split == "val", "split"].eq("val").all()
    assert audit["pairwise_min_dist_raw_m"]["fit__val"] >= 50
    assert audit["pairwise_min_dist_tile_m"]["fit__val"] >= 50

def test_conflicting_gps_fixes_cannot_release_a_holdout_snapshot():
    scanner = pd.DataFrame({"measurement_id": [106208, 106208],
                            "local_x": [1408.22, -774.69], "local_y": [-1444.59, -595.58]})
    _, spatial, _ = next(local_splits(scanner, {}))
    assert spatial.split.eq("outer_holdout").all()


def test_calibrated_delta_pairs_by_id_and_only_common_valid_rows():
    from src.experiments.calibrated_splits import compare

    raw = pd.DataFrame(dict(row_id=["a", "b", "c"], cell_id=[1, 2, 3],
                            earfcn=[1700] * 3, measured_dbm=[-90.] * 3,
                            predicted_dbm=[-96., -110., -150.], valid=[True, True, False]))
    cal = raw.assign(predicted_dbm=[-88., -150., -91.], valid=[True, False, True])
    result = compare("road", raw, cal.iloc[::-1])
    assert result["raw_mae_db"] == 13
    assert result["calibrated_mae_db"] == 1.5
    assert result["common_valid"] == 1
    assert result["paired_delta_db"] == -4
    with pytest.raises(AssertionError):
        compare("road", raw, cal.iloc[:2])
    with pytest.raises(ValueError, match="No common"):
        compare("road", raw, cal.assign(valid=[False, False, True]))
