"""Export the network weights of a geoml Lightning checkpoint to safetensors (no geoml needed).

Keeps the ``network.network.`` entries (the smp Unet inside geoml's GeomlNetworkWrapper), strips the prefix,
checks that they load into the Unet of the model folder's model.json, and writes the file's sha256 into the
matching entry of model.json's ``members``.

Example:
    uv run python scripts/export_geoml_checkpoint.py ckpt/helofytt.ckpt models/helofytt/v2 helofytt_v2.safetensors
"""

import json
from pathlib import Path

import click
import torch
from loguru import logger
from safetensors.torch import save_file

from marinkart.inference.model import build_unet, sha256

PREFIX = "network.network."


@click.command()
@click.argument("ckpt", type=click.Path(exists=True, path_type=Path))
@click.argument("model_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("name")
def main(ckpt: Path, model_dir: Path, name: str) -> None:
    state = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
    weights = {k[len(PREFIX) :]: v.contiguous() for k, v in state.items() if k.startswith(PREFIX)}
    if not weights:
        raise click.ClickException(f"{ckpt}: no {PREFIX}* entries")
    spec = json.loads((model_dir / "model.json").read_text())
    build_unet(spec["network"]).load_state_dict(weights)  # strict: every key matches
    out = model_dir / name
    save_file(weights, out, metadata={"source": ckpt.name})
    digest = sha256(out)
    member = next((m for m in spec["members"] if m["weights"] == name), None)
    if member is None:
        raise click.ClickException(f"{model_dir}/model.json has no member with weights {name}")
    member["sha256"] = digest
    (model_dir / "model.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    logger.info(f"{out}: {len(weights)} tensors, sha256 {digest} written to model.json")


if __name__ == "__main__":
    main()
