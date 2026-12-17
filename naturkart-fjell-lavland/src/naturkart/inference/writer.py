"""Blend overlapping windows and write the prediction rasters.

Each window is weighted by a cosine ramp over its outer ``overlap`` pixels (no ramp on sides at the edge of the
output), and probabilities x weight and the weight are summed as whole hundredths in uint16.
The final rasters divide by the summed weight. Outputs per group, as Cloud Optimized GeoTIFFs (ZSTD, 512 px
tiles, nearest overviews 2-64), nodata 255:

- ``<group>_raw``: probability per class in percent (uint8, one band per class),
- ``<group>_class`` and ``<group>_confidence`` (index and percent of the most likely class; class groups only),
- ``<group>_normalized_entropy`` and ``<group>_normalized_mi``: 0-100 (uint8; class groups only),
- ``<group>_scaled_mi.vrt``: normalized_mi x normalized_entropy / 100 = mutual information / log2(classes), the
  uncertainty layer of the delivered maps, as a derived VRT band over the two rasters.

With ``stack`` (models with several output groups, e.g. the LM variables) the raw bands of all groups go into one
COG ``<prefix>_<stack>.tif`` (band descriptions from the levels' ``band``), with one VRT per group,
``<prefix>_<stack>_<group>_raw.vrt``.
"""

from pathlib import Path

import numpy as np
import rasterio
import rasterio.shutil
from affine import Affine
from rasterio.enums import Resampling

COG_OPTIONS = {
    "BIGTIFF": "YES",
    "BLOCKSIZE": 512,
    "COMPRESS": "ZSTD",
    "LEVEL": 9,
    "OVERVIEWS": "FORCE_USE_EXISTING",
    "NUM_THREADS": "ALL_CPUS",
    "SPARSE_OK": "FALSE",
}
OVERVIEW_LEVELS = [2, 4, 8, 16, 32, 64]
NODATA = 255


def blend_weights(h: int, w: int, overlap: int, flat: tuple[bool, bool, bool, bool]) -> np.ndarray:
    """Cosine ramp over ``overlap`` pixels per side, 1 inside; ``flat`` (top, bottom, left, right) sides stay 1."""

    def ramp(size, flat_start, flat_end):
        r = np.ones(size, dtype=np.float32)
        if overlap <= 0 or size <= 2 * overlap:
            return r
        t = np.linspace(0, np.pi, overlap, endpoint=False, dtype=np.float32)
        up = 0.5 * (1.0 - np.cos(t))
        if not flat_start:
            r[:overlap] = up
        if not flat_end:
            r[-overlap:] = up[::-1]
        return r

    top, bottom, left, right = flat
    return ramp(h, top, bottom)[:, None] * ramp(w, left, right)[None, :]


class BlendWriter:
    """Accumulates window outputs on the output grid and writes the final rasters."""

    def __init__(
        self,
        out_dir: Path,
        prefix: str,
        transform: Affine,
        width: int,
        height: int,
        crs,
        groups: list[dict],
        overlap: int,
        uncertainty: bool = True,
        stack: str | None = None,
    ):
        self.out_dir, self.prefix, self.stack = Path(out_dir), prefix, stack
        self.transform, self.width, self.height, self.crs = transform, width, height, crs
        self.groups, self.overlap, self.uncertainty = groups, overlap, uncertainty
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # bands per group: probabilities [+ normalized_entropy, normalized_mi], then one weight band
        self.layout = [(g["name"], len(g["levels"]) + (2 if uncertainty else 0)) for g in groups]
        n_bands = sum(n for _, n in self.layout) + 1
        self._acc_path = self.out_dir / f".{prefix}_blend.npy"
        self.acc = np.lib.format.open_memmap(self._acc_path, mode="w+", dtype=np.uint16, shape=(n_bands, height, width))

    def add(self, bounds: tuple, outputs: dict[str, np.ndarray]) -> None:
        """Add one window: ``outputs[name]`` (bands, h, w) float32 per group (+ its uncertainty bands)."""
        bands = []
        for name, _ in self.layout:
            bands.append(outputs[name])
            if self.uncertainty:
                bands += [outputs[f"{name}_normalized_entropy"], outputs[f"{name}_normalized_mi"]]
        h, w = bands[0].shape[-2:]
        res = self.transform.a
        col, row = (bounds[0] - self.transform.c) / res, (self.transform.f - bounds[3]) / res
        if abs(col - round(col)) > 1e-3 or abs(row - round(row)) > 1e-3:
            raise ValueError(f"window {bounds} is not on the output grid")
        col, row = round(col), round(row)
        tol = res / 2
        flat = (
            row <= tol / res,
            row + h >= self.height - tol / res,
            col <= tol / res,
            col + w >= self.width - tol / res,
        )
        weights = blend_weights(h, w, self.overlap, flat)
        stacked = np.concatenate([*bands, weights[None]], axis=0).astype(np.float32, copy=False)
        stacked[:-1] *= weights[None]
        stacked = np.round(stacked * 100).clip(0, 65535).astype(np.uint16)
        r0, c0 = max(row, 0), max(col, 0)
        r1, c1 = min(row + h, self.height), min(col + w, self.width)
        if r1 > r0 and c1 > c0:
            self.acc[:, r0:r1, c0:c1] += stacked[:, r0 - row : r1 - row, c0 - col : c1 - col]

    def finalize(self) -> list[Path]:
        """Write the COGs (and the scaled MI VRTs); returns the written paths."""
        written, stacked = [], []
        weight = self.acc[-1].astype(np.float32)
        valid = weight > 0
        start = 0
        for (name, n), group in zip(self.layout, self.groups, strict=True):
            n_prob = len(group["levels"])
            norm = np.zeros((n, self.height, self.width), dtype=np.float32)
            np.divide(self.acc[start : start + n].astype(np.float32), weight, out=norm, where=valid)
            start += n
            probs = norm[:n_prob]
            rasters = {"raw": np.rint(probs * 100).astype(np.uint8)}
            if self.uncertainty:
                rasters["class"] = probs.argmax(axis=0).astype(np.uint8)[None]
                rasters["confidence"] = np.rint(probs.max(axis=0) * 100).astype(np.uint8)[None]
                for i, kind in enumerate(("normalized_entropy", "normalized_mi")):
                    rasters[kind] = np.rint(np.clip(norm[n_prob + i] * 100, 0, 100)).astype(np.uint8)[None]
            for kind, data in rasters.items():
                data[:, ~valid] = NODATA
                if kind == "raw" and self.stack:
                    stacked.append((name, data, [lv["band"] for lv in group["levels"]]))
                    continue
                path = self.out_dir / f"{self.prefix}_{name}_{kind}.tif"
                self._write_cog(path, data, group["levels"] if kind == "class" else None)
                written.append(path)
            if self.uncertainty:
                written.append(self._write_scaled_mi_vrt(name))
        if stacked:
            written += self._write_stack(stacked)
        del self.acc
        self._acc_path.unlink()
        return written

    def _write_stack(self, groups: list[tuple[str, np.ndarray, list[str]]]) -> list[Path]:
        """One COG with the raw bands of all groups, plus a VRT per group selecting its bands."""
        path = self.out_dir / f"{self.prefix}_{self.stack}.tif"
        names = [n for _, _, band_names in groups for n in band_names]
        self._write_cog(path, np.concatenate([d for _, d, _ in groups]), None, names)
        written, first = [path], 1
        for name, data, _ in groups:
            bands = "".join(
                f"""
  <VRTRasterBand dataType="Byte" band="{i + 1}">
    <NoDataValue>{NODATA}</NoDataValue>
    <SimpleSource><SourceFilename relativeToVRT="1">{path.name}</SourceFilename><SourceBand>{first + i}</SourceBand></SimpleSource>
  </VRTRasterBand>"""
                for i in range(len(data))
            )
            vrt = self.out_dir / f"{path.stem}_{name}_raw.vrt"
            vrt.write_text(self._vrt_header() + bands + "\n</VRTDataset>\n")
            written.append(vrt)
            first += len(data)
        return written

    def _vrt_header(self) -> str:
        gt = ", ".join(repr(float(v)) for v in self.transform.to_gdal())
        return (
            f'<VRTDataset rasterXSize="{self.width}" rasterYSize="{self.height}">\n'
            f"  <SRS>EPSG:{self.crs.to_epsg()}</SRS>\n  <GeoTransform>{gt}</GeoTransform>"
        )

    def _write_cog(self, path: Path, data: np.ndarray, levels: list[dict] | None, names: list[str] | None = None):
        tmp = path.with_suffix(".tmp.tif")
        profile = {
            "driver": "GTiff",
            "width": self.width,
            "height": self.height,
            "count": data.shape[0],
            "dtype": "uint8",
            "crs": self.crs,
            "transform": self.transform,
            "nodata": NODATA,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "zstd",
            "zstd_level": 1,
            "predictor": 2,
            "interleave": "band",
            "BIGTIFF": "YES",
        }
        with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS", COMPRESS_OVERVIEW="ZSTD", ZSTD_LEVEL_OVERVIEW=1):
            with rasterio.open(tmp, "w", **profile) as dst:
                if levels is not None:  # colour table before any pixel data
                    table = {lv["index"]: (*lv["color"], 255)[:4] for lv in levels}
                    table[NODATA] = (0, 0, 0, 0)
                    dst.write_colormap(1, table)
                    dst.update_tags(1, **{f"CLASS_{lv['index']}": f"{lv['code']} ({lv['label']})" for lv in levels})
                for i, n in enumerate(names or []):
                    dst.set_band_description(i + 1, n)
                dst.write(data)
                dst.build_overviews(OVERVIEW_LEVELS, Resampling.nearest)
            rasterio.shutil.copy(tmp, path, driver="COG", **COG_OPTIONS)
        tmp.unlink()

    def _write_scaled_mi_vrt(self, name: str) -> Path:
        """``<group>_scaled_mi.vrt``: Byte band = normalized_mi x normalized_entropy x 0.01 (nodata propagates)."""
        sources = "".join(
            f'\n    <SimpleSource><SourceFilename relativeToVRT="1">{self.prefix}_{name}_{k}.tif</SourceFilename>'
            f"<SourceBand>1</SourceBand></SimpleSource>"
            for k in ("normalized_mi", "normalized_entropy")
        )
        path = self.out_dir / f"{self.prefix}_{name}_scaled_mi.vrt"
        path.write_text(f"""{self._vrt_header()}
  <VRTRasterBand dataType="Byte" band="1" subClass="VRTDerivedRasterBand">
    <Description>Mutual information of the ensemble scaled by its maximum, 0-100 (normalized_mi x normalized_entropy / 100)</Description>
    <NoDataValue>255</NoDataValue>
    <PixelFunctionType>mul</PixelFunctionType>
    <PixelFunctionArguments k="0.01" propagateNoData="true"/>
    <SourceTransferType>Float32</SourceTransferType>{sources}
  </VRTRasterBand>
</VRTDataset>
""")
        return path
