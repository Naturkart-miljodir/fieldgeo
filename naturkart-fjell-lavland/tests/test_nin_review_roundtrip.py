"""The expert review round trip on synthetic data: `nin review create` (selection, review units, the deck),
`nin review ingest` (a deck export validated against sent.gpkg) and the verdicts' effect at combine."""

from __future__ import annotations

import csv
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from click.testing import CliRunner
from rasterio.transform import from_origin
from shapely.geometry import box

from naturkart.cli import cli
from naturkart.nin.review import apply_review_verdicts
from naturkart.nin.review_create import create_review
from naturkart.nin.review_deck import EXPORT_COLUMNS
from naturkart.nin.review_ingest import ingest_review

X0, Y0, SIZE = 500000.0, 7000000.0, 300  # top-left corner and side (1 m pixels) of the rasters


def _square(i: int, j: int) -> box:
    return box(X0 + 100 + 20 * i, Y0 - 120 - 20 * j, X0 + 120 + 20 * i, Y0 - 100 - 20 * j)


def _raster(path: Path, data: np.ndarray, dtype: str, nodata: float | None) -> str:
    profile = {"driver": "GTiff", "width": SIZE, "height": SIZE, "count": data.shape[0], "dtype": dtype}
    with rasterio.open(
        path, "w", **profile, crs="EPSG:25833", transform=from_origin(X0, Y0, 1.0, 1.0), nodata=nodata
    ) as dst:
        dst.write(data.astype(dtype))
    return str(path)


@pytest.fixture
def harmonized(tmp_path) -> gpd.GeoDataFrame:
    """Two touching NA-TA01 polygons (one slide), an NA-TC08 polygon, a polygon of a batch that needs a review, a
    mosaic, a negative label and a polygon outside the rasters."""
    rows = [
        ("ds_a1", "b", "NA-TA01", "positive", False, _square(0, 0)),
        ("ds_a2", "b", "NA-TA01", "positive", False, _square(1, 0)),
        ("ds_c", "b", "NA-TC08", "positive", False, _square(0, 3)),
        ("ds_f", "rule", "NA-TE02", "positive", True, _square(3, 3)),
        ("ds_m", "b", "NA-TA01", "positive", False, _square(5, 5)),
        ("ds_m", "b", "NA-TC08", "positive", False, _square(5, 5)),
        ("ds_n", "b", None, "negative", False, _square(7, 0)),
        ("ds_out", "b", "NA-TA01", "positive", False, box(X0 + 400, Y0 - 50, X0 + 420, Y0 - 30)),
    ]
    gdf = gpd.GeoDataFrame(
        [r[:5] for r in rows],
        columns=["polygon_id", "source_batch", "nin3_hovedtype", "label_type", "requires_review"],
        geometry=[r[5] for r in rows],
        crs="EPSG:25833",
    )
    gdf["dataset_id"] = "ds"
    gdf["registration_id"] = [f"ds_{i}" for i in range(len(gdf))]
    gdf["nin3_hovedtype_name"] = None
    gdf["nin3_kle"] = gdf["nin3_hovedtype"].map({"NA-TC08": "TC08-M005-01"})
    gdf["nin3_grunntype"] = None
    gdf["survey_date"] = pd.to_datetime("2025-08-01", utc=True)
    (tmp_path / "harmonized").mkdir()
    gdf.to_parquet(tmp_path / "harmonized" / "ds.parquet", index=False)
    return gdf


@pytest.fixture
def config(tmp_path) -> Path:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    deck = {
        "rgb": _raster(tmp_path / "rgb.tif", rng.integers(0, 255, (3, SIZE, SIZE)), "uint8", None),
        "dtm": _raster(tmp_path / "dtm.tif", (500 + 0.1 * xx + 3 * np.sin(yy / 10))[None], "float32", -9999),
        "chm": _raster(tmp_path / "chm.tif", np.where(xx > 150, 12.0, 0.0)[None], "float32", -9999),
        "panel_px": 64,
    }
    return _config(tmp_path, "r1", {"aoi": deck["rgb"]}, deck=deck, on_suggestion="relabel")


def _config(tmp_path: Path, name: str, select: dict, **extra) -> Path:
    path = tmp_path / f"{name}.yaml"
    deck = extra.pop("deck", None) or yaml.safe_load((tmp_path / "r1.yaml").read_text())["deck"]
    path.write_text(yaml.safe_dump({"name": name, "reviewer": "Reviewer A", "select": select, "deck": deck, **extra}))
    return path


def _create(tmp_path: Path, config: Path) -> gpd.GeoDataFrame:
    args = ["nin", "review", "create", str(config), "--source", str(tmp_path / "harmonized")]
    result = CliRunner().invoke(cli, [*args, "--reviews-dir", str(tmp_path / "reviews")], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return gpd.read_file(tmp_path / "reviews" / config.stem / "sent.gpkg", layer="review")


def _export(sent: gpd.GeoDataFrame, choices: dict[str, tuple], reviewer: str, path: Path) -> Path:
    """A deck export as the browser writes it: choices maps a slide's first polygon_id to (choice, verdict,
    suggestion)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(EXPORT_COLUMNS)
        for unit, rows in sent.groupby("review_unit"):
            ids = sorted(rows["polygon_id"])
            if ids[0] not in choices:
                continue
            choice, verdict, suggestion = choices[ids[0]]
            first = rows.iloc[0]
            ts = f"2025-01-01T10:00:{int(unit):02d}.000Z"
            writer.writerow(
                [unit, first["nin3_hovedtype"], ";".join(ids), choice, verdict, suggestion, "", reviewer, ts]
                + [first["deck"], first["slide"]]
            )
    return path


def test_create_selects_single_registrations_inside_the_aoi(tmp_path, harmonized, config):
    sent = _create(tmp_path, config)
    assert sorted(sent["polygon_id"]) == ["ds_a1", "ds_a2", "ds_c", "ds_f"]
    units = sent.set_index("polygon_id")["review_unit"]
    assert units["ds_a1"] == units["ds_a2"] and units.nunique() == 3  # touching, same batch and type: one slide
    review = tmp_path / "reviews" / "r1"
    assert {p.name for p in review.iterdir()} == {"sent.gpkg", "review.yaml", "README.md", "r1.html"}
    deck = (review / "r1.html").read_text(encoding="utf-8")
    assert deck.count('<section class="slide"') == 3
    assert deck.count("data:image/jpeg;base64,") == 9 and deck.count("data:image/png;base64,") == 3
    assert 'src="http' not in deck and 'href="http' not in deck  # every image embedded: works offline
    with pytest.raises(click.ClickException, match="exists"):
        create_review(config, tmp_path / "harmonized", tmp_path / "reviews")


def test_ingest_writes_the_verdicts_combine_applies(tmp_path, harmonized, config):
    sent = _create(tmp_path, config)
    choices = {
        "ds_a1": ("NA-TA01", "keep", ""),
        "ds_c": ("NA-TA01", "discard", "NA-TA01"),
        "ds_f": ("NA-TE02", "keep", ""),
    }
    review = tmp_path / "reviews" / "r1"
    returned = _export(sent, choices, "Reviewer A", tmp_path / "r1_verdicts_Reviewer_A.csv")
    result = CliRunner().invoke(cli, ["nin", "review", "ingest", str(review), str(returned)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert (review / "returned" / returned.name).exists()

    verdicts = pd.read_parquet(review / "verdicts.parquet").set_index("polygon_id")
    assert verdicts["qa_verdict"].to_dict() == {"ds_a1": "keep", "ds_a2": "keep", "ds_c": "discard", "ds_f": "keep"}
    assert verdicts.loc["ds_c", "qa_suggested_hovedtype"] == "NA-TA01"
    assert (verdicts["review_name"] == "r1").all()

    out, _ = apply_review_verdicts(harmonized, tmp_path / "reviews")
    kept = out.set_index("polygon_id")
    assert kept.loc["ds_c", "nin3_hovedtype"] == "NA-TA01" and kept.loc["ds_c", "relabelled_by_review"]
    assert pd.isna(kept.loc["ds_c", "nin3_kle"])
    assert kept.loc["ds_f", "kept_by_review"]  # a batch that needs a review enters with a keep


def test_ingest_rejects_an_export_of_other_polygons(tmp_path, harmonized, config):
    sent = _create(tmp_path, config)
    sent.loc[sent["polygon_id"] == "ds_c", "polygon_id"] = "ds_other"
    returned = _export(sent, {"ds_other": ("NA-TC08", "keep", "")}, "Reviewer A", tmp_path / "wrong.csv")
    review = tmp_path / "reviews" / "r1"
    with pytest.raises(click.ClickException, match="differ from what was sent"):
        ingest_review(review, returned)
    assert not (review / "returned").exists() and not (review / "verdicts.parquet").exists()


def test_stricter_verdict_wins_across_reviewers(tmp_path, harmonized, config):
    sent = _create(tmp_path, config)
    exports = tmp_path / "exports"
    exports.mkdir()
    _export(sent, {"ds_c": ("NA-TC08", "keep", "")}, "Reviewer A", exports / "a.csv")
    _export(sent, {"ds_c": ("unsure", "unsure", "")}, "Reviewer B", exports / "b.csv")
    verdicts = pd.read_parquet(ingest_review(tmp_path / "reviews" / "r1", exports)).set_index("polygon_id")
    assert verdicts.loc["ds_c", "qa_verdict"] == "unsure"
    assert verdicts.loc["ds_c", "reviewer"] == "Reviewer B"
    assert verdicts["qa_verdict"].isna().sum() == 3  # the other slides got no verdict


def test_reviewed_polygons_are_sent_again_only_when_named(tmp_path, harmonized, config):
    sent = _create(tmp_path, config)
    ingest_review(
        tmp_path / "reviews" / "r1",
        _export(sent, {"ds_c": ("unsure", "unsure", ""), "ds_a1": ("NA-TA01", "keep", "")}, "A", tmp_path / "a.csv"),
    )
    second = _create(tmp_path, _config(tmp_path, "r2", {"datasets": ["ds"]}))
    assert sorted(second["polygon_id"]) == ["ds_f", "ds_out"]
    from_reviews = {"from_reviews": [{"review": "r1", "verdicts": ["unsure"]}]}
    third = _create(tmp_path, _config(tmp_path, "r3", from_reviews))
    assert third["polygon_id"].tolist() == ["ds_c"]
