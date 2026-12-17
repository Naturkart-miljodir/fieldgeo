"""Write the prediction rasters: blend overlapping windows (BlendWriter, the sat ensemble) or cut them (CutWriter,
the single helofytt and littoral models, as geoml wrote them).

Each window is weighted by a cosine ramp over its outer ``overlap`` pixels (no ramp on sides at the edge of the
output), and probabilities x weight and the weight are summed as whole hundredths in uint16.
The final rasters divide by the summed weight. Outputs per group, as Cloud Optimized GeoTIFFs (ZSTD, 512 px
tiles, nearest overviews 2-64), nodata 255:

- ``<group>_raw``: probability per class in percent (uint8, one band per class),
- ``<group>_class`` and ``<group>_confidence`` (index and percent of the most likely class; class groups only),
- ``<group>_normalized_entropy`` and ``<group>_normalized_mi``: 0-100 (uint8; class groups only),
- ``<group>_scaled_mi.vrt``: normalized_mi x normalized_entropy / 100 = mutual information / log2(classes), the
  uncertainty layer of the delivered maps, as a derived VRT band over the two rasters.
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


def write_cog(
    path: Path,
    data: np.ndarray,
    transform: Affine,
    crs,
    levels: list[dict] | None = None,
    names: list[str] | None = None,
    nodata: float = NODATA,
    resampling: Resampling = Resampling.nearest,
    tags: dict | None = None,
) -> None:
    """COG of ``data``'s dtype (ZSTD, 512 px tiles, overviews 2-64 by ``resampling``, uint8 nodata 255 by default);
    ``levels`` adds a colour table and class tags, ``tags`` dataset tags."""
    tmp = path.with_suffix(".tmp.tif")
    profile = {
        "driver": "GTiff",
        "width": data.shape[2],
        "height": data.shape[1],
        "count": data.shape[0],
        "dtype": data.dtype.name,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "zstd",
        "zstd_level": 1,
        "predictor": 3 if np.issubdtype(data.dtype, np.floating) else 2,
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
            if tags:
                dst.update_tags(**tags)
            dst.write(data)
            dst.build_overviews(OVERVIEW_LEVELS, resampling)
        rasterio.shutil.copy(tmp, path, driver="COG", **COG_OPTIONS)
    tmp.unlink()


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
        flat_edges: bool = True,
    ):
        """``flat_edges``: window sides on (or past) the output edge do not taper, as in geoml, where no other
        window covers those pixels. Off on a fixed window lattice: there the delivered run's windows were interior,
        tapered on every side, and every window covering a pixel of the output is predicted."""
        self.flat_edges = flat_edges
        self.out_dir, self.prefix = Path(out_dir), prefix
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
        if not self.flat_edges:
            flat = (False, False, False, False)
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
        written = []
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
                path = self.out_dir / f"{self.prefix}_{name}_{kind}.tif"
                names = [lv["code"] for lv in group["levels"]] if kind == "raw" else None
                write_cog(path, data, self.transform, self.crs, group["levels"] if kind == "class" else None, names)
                written.append(path)
            if self.uncertainty:
                written.append(self._write_scaled_mi_vrt(name))
        del self.acc
        self._acc_path.unlink()
        return written

    def _vrt_header(self) -> str:
        gt = ", ".join(repr(float(v)) for v in self.transform.to_gdal())
        return (
            f'<VRTDataset rasterXSize="{self.width}" rasterYSize="{self.height}">\n'
            f"  <SRS>EPSG:{self.crs.to_epsg()}</SRS>\n  <GeoTransform>{gt}</GeoTransform>"
        )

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


class CutWriter:
    """geoml's own predict writer (``write_config`` mode raw): each window's outer ``overlap`` pixels are cut off
    on every side and the rest written as floor(probability x 100) in uint8, later windows overwriting earlier
    ones. With stride = size - 2 x overlap the cut windows abut, so the order does not matter. Pixels no window
    covers stay nodata (255), the outer ``overlap`` pixels of the area included.

    Writes one COG per group: ``<prefix>_<group>_raw.tif`` (one band per class)."""

    def __init__(self, out_dir: Path, prefix: str, transform: Affine, width: int, height: int, crs, groups, overlap):
        self.out_dir, self.prefix = Path(out_dir), prefix
        self.transform, self.width, self.height, self.crs = transform, width, height, crs
        self.groups, self.overlap = groups, overlap
        self.out_dir.mkdir(parents=True, exist_ok=True)
        n_bands = sum(len(g["levels"]) for g in groups)
        self._acc_path = self.out_dir / f".{prefix}_cut.npy"
        self.acc = np.lib.format.open_memmap(self._acc_path, mode="w+", dtype=np.uint8, shape=(n_bands, height, width))
        self.acc[:] = NODATA

    def add(self, bounds: tuple, outputs: dict[str, np.ndarray]) -> None:
        data = np.concatenate([outputs[g["name"]] for g in self.groups], axis=0)
        o = self.overlap
        if o > 0:
            data = data[:, o:-o, o:-o]
        data = (data * 100).astype(np.uint8)  # floor, as geoml
        h, w = data.shape[-2:]
        res = self.transform.a
        col = (bounds[0] - self.transform.c) / res + o
        row = (self.transform.f - bounds[3]) / res + o
        if abs(col - round(col)) > 1e-3 or abs(row - round(row)) > 1e-3:
            raise ValueError(f"window {bounds} is not on the output grid")
        col, row = round(col), round(row)
        r0, c0 = max(row, 0), max(col, 0)
        r1, c1 = min(row + h, self.height), min(col + w, self.width)
        if r1 > r0 and c1 > c0:
            self.acc[:, r0:r1, c0:c1] = data[:, r0 - row : r1 - row, c0 - col : c1 - col]

    def finalize(self) -> list[Path]:
        written, start = [], 0
        for g in self.groups:
            n = len(g["levels"])
            path = self.out_dir / f"{self.prefix}_{g['name']}_raw.tif"
            data = np.ascontiguousarray(self.acc[start : start + n])
            write_cog(path, data, self.transform, self.crs, None, [lv["code"] for lv in g["levels"]])
            written.append(path)
            start += n
        del self.acc
        self._acc_path.unlink()
        return written
