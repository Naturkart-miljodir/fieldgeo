"""End to end: `naturkart nin` on the dummy NiN sources.

Runs harmonize -> combine -> ml-dataset through the command line on the shipped
configs (configs/nin/), dummy inputs (data/nin/) and example reviews
(data/nin/reviews/), writing everything into tmp_path.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
import shapely
from click.testing import CliRunner

from naturkart.cli import cli

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs" / "nin"
REVIEWS = REPO_ROOT / "data" / "nin" / "reviews"
CROPS = {
    "fjell": (510750, 7381250, 513250, 7383750),
    "lavland": (250000, 6595000, 252500, 6597500),
}


def _invoke(*args: str) -> None:
    result = CliRunner().invoke(cli, ["nin", *args], catch_exceptions=False)
    assert result.exit_code == 0, result.output


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Run the whole chain once; config paths are relative to the repo root."""
    out = tmp_path_factory.mktemp("nin")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(REPO_ROOT)
        for config in sorted((CONFIGS / "datasets").glob("*.yaml")):
            _invoke("harmonize", str(config), "--output-dir", str(out / "harmonized"))
        _invoke(
            "combine",
            "--harmonized-dir",
            str(out / "harmonized"),
            "-o",
            str(out / "combined" / "nin_combined.parquet"),
            "--reviews-dir",
            str(REVIEWS),
        )
        _invoke("combine", "--harmonized-dir", str(out / "harmonized"), "-o", str(out / "unreviewed.parquet"))
        _invoke(
            "ml-dataset",
            str(CONFIGS / "ml_datasets" / "fjell_lavland_onehot.yaml"),
            "--source",
            str(out / "combined" / "nin_combined.parquet"),
            "--output-dir",
            str(out / "ml"),
        )
    return out


def test_every_source_is_harmonized_with_a_report(chain):
    names = {p.stem for p in (chain / "harmonized").glob("*.parquet")}
    assert names == {p.stem for p in (CONFIGS / "datasets").glob("*.yaml")}
    for name in names:
        gdf = gpd.read_parquet(chain / "harmonized" / f"{name}.parquet")
        assert len(gdf) > 0
        if (gdf["label_type"] == "negative").all():  # expert-rejected predictions, no report
            assert gdf["rejected_nin3_hovedtype"].str.startswith("NA-").all()
            assert gdf["source_batch"].str.contains(";").any()  # one polygon rejected in two files
            continue
        assert gdf["nin3_hovedtype"].str.startswith("NA-").all()
        assert (chain / "harmonized" / f"{name}_report.json").exists()


def test_nin23_source_is_converted_to_nin3(chain):
    gdf = gpd.read_parquet(chain / "harmonized" / "natur_i_vern.parquet")
    assert (gdf["nin_version"] == "NiN2.3").all()
    assert gdf["original_nin_codes"].str.startswith("NA_").all()  # as recorded
    assert gdf["nin3_hovedtype"].str.match(r"^NA-[A-Z]{2}\d{2}").all()


def test_combined_holds_every_harmonized_row(chain):
    combined = gpd.read_parquet(chain / "unreviewed.parquet")
    harmonized = [gpd.read_parquet(p) for p in (chain / "harmonized").glob("*.parquet")]
    # no reviews given: batches that require one stay out, only expert-drawn batches count as kept
    assert len(combined) == sum(int((~h["requires_review"].fillna(False).astype(bool)).sum()) for h in harmonized)
    assert (combined["kept_by_review"] == combined["expert_verified"].fillna(False).astype(bool)).all()


def test_example_reviews_keep_discard_and_relabel(chain):
    combined = gpd.read_parquet(chain / "combined" / "nin_combined.parquet")
    harmonized = pd.concat([gpd.read_parquet(p) for p in (chain / "harmonized").glob("*.parquet")])
    verdicts = pd.concat([pd.read_parquet(p) for p in REVIEWS.glob("*/verdicts.parquet")])
    # the verdicts address the dummy polygons by polygon_id: rebuild them when data/nin/ changes
    assert set(verdicts["polygon_id"]) <= set(harmonized["polygon_id"])
    relabelled = combined[combined["relabelled_by_review"]]
    assert sorted(relabelled["nin3_hovedtype"]) == ["NA-TD01", "NA-TE08"]  # discards that suggest a hovedtype
    discarded = set(verdicts.loc[verdicts["qa_verdict"] == "discard", "polygon_id"]) - set(relabelled["polygon_id"])
    assert discarded and not discarded & set(combined["polygon_id"])
    # rows of batches that need a review enter only with a keep (or relabel) verdict
    flagged = combined[combined["requires_review"].fillna(False).astype(bool)]
    kept = set(verdicts.loc[verdicts["qa_verdict"] == "keep", "polygon_id"]) | set(relabelled["polygon_id"])
    assert len(flagged) > 0 and set(flagged["polygon_id"]) <= kept
    assert len(combined) > len(gpd.read_parquet(chain / "unreviewed.parquet"))


@pytest.mark.parametrize("crop", CROPS)
def test_ml_dataset_has_onehot_rows_in_both_crops(chain, crop):
    ml = gpd.read_parquet(chain / "ml" / "fjell_lavland_onehot_20261028.parquet")
    label_cols = [c for c in ml.columns if c.startswith("NA-")]
    assert label_cols
    rows = ml[ml.intersects(shapely.box(*CROPS[crop]))]
    assert len(rows) > 0
    # one class per row (ambiguous_policy: own_column)
    assert ((rows[label_cols] == 1).sum(axis=1) == 1).all()
    assert rows[label_cols].isin([0, 1]).all().all()
    assert (chain / "ml" / "fjell_lavland_onehot_20261028.yaml").exists()
    assert (chain / "ml" / "fjell_lavland_onehot_20261028_target_report.json").exists()
