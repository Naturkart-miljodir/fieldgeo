"""models/: every member's weights match model.json, the provenance fields are there, nothing internal is named."""

import json
from pathlib import Path

import pytest

from marinkart.inference.model import load_model, sha256

ROOT = Path(__file__).parents[1]
MODELS = sorted(ROOT.glob("models/*/*/model.json"))
MEMBER_FIELDS = {"name", "weights", "sha256", "source_checkpoint", "source_sha256", "epoch", "global_step",
                 "training_config"}


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.parent.name)
def test_members(path):
    model = json.loads(path.read_text())
    assert model["members"]
    for member in model["members"]:
        assert MEMBER_FIELDS <= set(member), MEMBER_FIELDS - set(member)
        assert "/" not in member["source_checkpoint"]
        assert sha256(path.parent / member["weights"]) == member["sha256"]
        assert (ROOT / member["training_config"]).exists()
    assert "provenance" in model


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.parent.name)
def test_no_internal_paths(path):
    text = path.read_text()
    for internal in ("/mnt/", "/home/", "08_RSA_Proc"):
        assert internal not in text


@pytest.mark.parametrize("path", [p for p in MODELS if "greenlidar" not in str(p)], ids=lambda p: p.parent.name)
def test_raster_models_load(path):
    model = load_model(path.parent)
    assert len(model.members) == len(json.loads(path.read_text())["members"])
