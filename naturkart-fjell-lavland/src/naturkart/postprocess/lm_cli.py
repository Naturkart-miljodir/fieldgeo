"""``naturkart postprocess-lm`` - LM sub-polygons for a hovedtype delivery.

    naturkart postprocess-lm --config configs/postprocess/fjell_lm.yaml \\
        --lm-raster PRED_lm_raw.tif --hovedtype HOVEDTYPE.gpkg \\
        --output-dir WORK_DIR --output LM.gpkg --merged-output LM_konservativ.gpkg

Splits every polygon of a delivered hovedtype map (the output of
``naturkart postprocess``) into pieces per LM variable (layers lm_vm,
lm_ki, lm_uf, lm_sv; see :mod:`naturkart.postprocess.lm_subpolygons`). As for
``run``, every option can come from a YAML file (``--config``), the command
line overrides it, and the options a run used are written to
OUTPUT_DIR/options.yaml. Tiles run in parallel with retries; a tile that
still fails stops the command before anything is merged, and ``--resume``
continues a run without redoing finished tiles.
"""

from __future__ import annotations

import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import click
import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyogrio
import rasterio
import shapely
import yaml
from loguru import logger
from tqdm import tqdm

from naturkart.postprocess.io import read_aoi, read_tiles, write_gpkg_layers
from naturkart.postprocess.lm import CombinedProb, LMRules, MergedLMRules, lm_rasters
from naturkart.postprocess.lm_subpolygons import (
    CONFLICT_COLUMN,
    GROUP_COLUMN,
    LAYERS,
    OWNER_COLUMN,
    ZONE_COLUMN,
    SubpolygonConfig,
    layer_styles,
    polygon_table,
    run_lm_subpolygon_tile,
    run_zone_tile,
)

# Waits between retries of a failed tile: long enough to ride out a
# multi-minute outage of a network mount.
LM_RETRY_DELAYS = (10, 30, 90)


def _config(ctx, param, value):
    """--config as for ``run`` (imported here: cli.py registers this command)."""
    from naturkart.postprocess.cli import _load_config

    return _load_config(ctx, param, value)


def _lm_tile_job(args) -> dict:
    """Worker entry point: one tile (``fn(tile_id, core, cfg, rules, out_dir)``)
    with retries; failures are returned, not raised."""
    fn, tile_id, core_wkb, cfg, rules, out_dir = args
    core = shapely.from_wkb(core_wkb)
    for attempt in range(len(LM_RETRY_DELAYS) + 1):
        try:
            return fn(tile_id, core, cfg, rules, out_dir)
        except Exception as e:  # noqa: BLE001 - reported per tile below
            if attempt == len(LM_RETRY_DELAYS):
                return {"tile_id": tile_id, "error": repr(e)}
            delay = LM_RETRY_DELAYS[attempt]
            logger.warning(f"tile {tile_id} attempt {attempt + 1} failed ({e!r}); retry in {delay}s")
            time.sleep(delay)


def _lm_tiles(tiles: str, tile_id_column: str | None, aoi: str | None, crs, limit: int) -> gpd.GeoDataFrame:
    aoi_geom = read_aoi(Path(aoi), crs) if aoi else None
    tile_gdf = read_tiles(Path(tiles), tile_id_column, aoi_geom, crs)
    if aoi_geom is not None:
        # read_tiles keeps tiles that merely touch the AOI edge
        tile_gdf = tile_gdf[shapely.area(shapely.intersection(tile_gdf.geometry.values, aoi_geom)) > 0]
    if limit:
        tile_gdf = tile_gdf.head(limit)
    if tile_gdf.empty:
        raise click.UsageError("no tiles selected")
    return tile_gdf


def _file_key(path: str | Path | None) -> list | None:
    """Path, size and mtime: enough to notice another input on --resume."""
    if path is None:
        return None
    st = Path(path).stat()
    return [str(Path(path).resolve()), st.st_size, int(st.st_mtime)]


def _read_tile_layer(files: list[Path], threads: int = 1, desc: str = "tile files") -> gpd.GeoDataFrame:
    """The tile files of one layer as one frame, rows in file order.

    Same result as concatenating ``gpd.read_parquet`` of each file, but the
    files are read as plain Arrow tables and the geometry and CRS are set up
    once, which is much faster over many tile files."""
    crs = gpd.read_parquet(files[0]).crs
    with ThreadPoolExecutor(max(1, threads)) as pool:
        tables = list(
            tqdm(
                pool.map(pq.read_table, files),
                total=len(files),
                desc=desc,
                unit="file",
                leave=False,
            )
        )
    # a column that is all empty in a tile has the Arrow type 'null' there
    table = pa.concat_tables(tables, promote_options="default")
    # the pandas dtypes (e.g. nullable integers) as a tile with all columns
    # filled has them; without the row index of that one tile
    full = next(
        (t for t in tables if t.schema.equals(table.schema, check_metadata=False)),
        tables[0],
    )
    meta = dict(full.schema.metadata or {})
    if b"pandas" in meta:
        pandas_meta = json.loads(meta[b"pandas"])
        pandas_meta["index_columns"] = []
        meta[b"pandas"] = json.dumps(pandas_meta).encode()
    table = table.replace_schema_metadata(meta)
    del tables, full
    df = table.to_pandas()
    del table
    df["geometry"] = shapely.from_wkb(df["geometry"].to_numpy())
    return gpd.GeoDataFrame(df, geometry="geometry", crs=crs)


def _check_resume_key(out: Path, key: dict, resume: bool) -> None:
    """Store the inputs and parameters of the run in OUT/resume_key.json; with
    ``resume`` they must equal those of the run that is continued."""
    path = out / "resume_key.json"
    key = json.loads(json.dumps(key, default=str))
    if resume and path.exists():
        old = json.loads(path.read_text())
        diff = sorted(k for k in {*old, *key} if old.get(k) != key.get(k))
        if diff:
            raise click.UsageError(
                f"--resume: {', '.join(diff)} differ from the run in {out} "
                "(resume_key.json); rerun without --resume or use another --output-dir"
            )
    path.write_text(json.dumps(key, indent=1))


def _stored_tiles(done_path: Path) -> dict[str, dict]:
    """Results in a ``.done.jsonl`` journal, by tile id."""
    stored: dict[str, dict] = {}
    if done_path.exists():
        for line in done_path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # torn last line of a killed run
                continue
            stored[str(r["tile_id"])] = r
    return stored


def _lm_worker_init(log: str | None) -> None:
    """Logging of a tile worker (started clean, so nothing is inherited)."""
    logger.remove()
    logger.add(lambda m: tqdm.write(m, end="", file=sys.stderr), level="INFO")
    if log:
        logger.add(log, enqueue=True, level="INFO")


def _run_lm_tiles(
    jobs: list,
    workers: int,
    out: Path,
    stats_name: str = "tile_stats.csv",
    resume: bool = False,
    log: Path | None = None,
) -> list[dict]:
    """Run the tile jobs; tiles that still fail after retries are listed in
    failed_tiles.txt and stop the command (nothing is merged).

    Every finished tile is appended to ``<stats stem>.done.jsonl`` (after its
    files are written); with ``resume`` the tiles listed there are not run
    again and their stored result is used."""
    done_path = out / f"{Path(stats_name).stem}.done.jsonl"
    results: list[dict] = []
    n_all = len(jobs)
    if resume and done_path.exists():
        stored = _stored_tiles(done_path)
        wanted = {str(j[1]) for j in jobs}
        results = [r for t, r in stored.items() if t in wanted]
        jobs = [j for j in jobs if str(j[1]) not in stored]
        # rewritten whole: a torn last line must not swallow the next record
        done_path.write_text("".join(json.dumps(r) + "\n" for r in results))
        logger.info(
            f"resume: {len(results):,} of {n_all:,} tiles already done ({done_path.name}), {len(jobs):,} to run"
        )
    else:
        done_path.unlink(missing_ok=True)
    with done_path.open("a") as done:

        def keep(r: dict) -> None:
            results.append(r)
            if "error" not in r:
                done.write(json.dumps(r, default=str) + "\n")
                done.flush()

        if workers > 1 and len(jobs) > 1:
            # spawn, not fork: a forked worker carries the memory of this
            # process (the polygon table) and turns it into its own copy as it runs
            with ProcessPoolExecutor(
                workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_lm_worker_init,
                initargs=(str(log) if log else None,),
            ) as pool:
                futures = [pool.submit(_lm_tile_job, j) for j in jobs]
                for fut in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="tiles",
                    unit="tile",
                    leave=False,
                ):
                    keep(fut.result())
        else:
            for j in tqdm(jobs, desc="tiles", unit="tile", leave=False):
                keep(_lm_tile_job(j))
    failed = [r for r in results if "error" in r]
    pd.DataFrame(results).to_csv(out / stats_name, index=False)
    if failed:
        for r in failed:
            logger.error(f"tile {r['tile_id']} failed: {r['error']}")
        (out / "failed_tiles.txt").write_text("".join(f"{r['tile_id']}\n" for r in failed))
        raise click.ClickException(
            f"{len(failed)}/{n_all} tiles failed (failed_tiles.txt); not merged (rerun with --resume to run only these)"
        )
    return results


def _parse_merges(merges: tuple[str, ...]) -> dict[str, list[list[str]]]:
    merge: dict[str, list[list[str]]] = {}
    for m in merges:
        var, _, levels = m.partition("=")
        if not levels:
            raise click.UsageError(f"--merge {m!r}: expected e.g. LM-SV=ab+cd")
        merge.setdefault(var, []).append(levels.split("+"))
    return merge


def _combined_prob(temperatures: str | None, polygons: str, layer: str, model_source: str) -> CombinedProb | None:
    """CombinedProb from a temperatures json and the polygons' p_NA-* columns."""
    if not temperatures:
        return None
    temps = json.loads(Path(temperatures).read_text())
    fields = pyogrio.read_info(polygons, layer=layer)["fields"]
    classes = [str(f)[2:] for f in fields if str(f).startswith("p_NA-")]
    if not classes:
        raise click.UsageError(f"--temperatures: no p_NA-* columns in {polygons}")
    col, _, val = model_source.partition("=")
    logger.info(f"combined probability: temperatures {temps}, classes {classes}")
    return CombinedProb(classes, temps, col, val)


@click.command("lm")
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False),
    callback=_config,
    is_eager=True,
    expose_value=False,
    help="YAML file with option defaults (e.g. configs/postprocess/fjell_lm.yaml); "
    "options on the command line override it.",
)
@click.option(
    "--hovedtype",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="The hovedtype polygons (output of 'naturkart postprocess'); stage a local copy of large files.",
)
@click.option("--hovedtype-layer", default="polygons", show_default=True)
@click.option("--hovedtype-column", default="nin_kode_fkid", show_default=True)
@click.option(
    "--lm-raster",
    required=True,
    type=click.Path(exists=True),
    help="LM level probabilities of 'naturkart predict' (% 0-100, 255 = no data): "
    "one raster with a band per variable and level (LM-VM_0a ... LM-SV_y), or a "
    "directory with one *lm_<v>_pred_raw.tif/.vrt per variable.",
)
@click.option(
    "--rules",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="LM rules CSV (allowed levels per hovedtype and bioklim zone, pair rules).",
)
@click.option(
    "--recipe",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Label recipe YAML of the LM model (levels, hovedtype implications).",
)
@click.option(
    "--bioklim",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Bioklim zone raster, values 1-7 = RM-SO a-g, 0 = nodata.",
)
@click.option(
    "--tiles",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Tiling (e.g. the SSB 1 km grid).",
)
@click.option("--tile-id-column", default=None)
@click.option(
    "--aoi",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Only tiles overlapping this AOI (by area, not just touching).",
)
@click.option("--output-dir", required=True, type=click.Path(file_okay=False))
@click.option(
    "--output",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="GeoPackage with one layer per variable (lm_vm, lm_ki, lm_uf, lm_sv).",
)
@click.option(
    "--merge",
    "merges",
    multiple=True,
    help="Levels to merge for --merged-output, e.g. LM-SV=ab+cd (repeatable).",
)
@click.option(
    "--merged-output",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Also write the merged-level version (needs --merge), a GeoPackage as for --output.",
)
@click.option(
    "--sigma",
    default=10.0,
    show_default=True,
    help="Smoothing of the probabilities within a hovedtype (Gaussian sigma, m).",
)
@click.option("--mmu", default=500.0, show_default=True, help="Minimum area (m2).")
@click.option(
    "--margin",
    default=100.0,
    show_default=True,
    help="Context (m) read around each tile for smoothing and the minimum area.",
)
@click.option(
    "--tolerance",
    default=1.0,
    show_default=True,
    help="coverage_simplify tolerance of the borders between pieces; 0 keeps the pixel edges.",
)
@click.option(
    "--smooth-iterations",
    default=8,
    show_default=True,
    help="Taubin smoothing iterations on the borders between pieces; 0 skips it.",
)
@click.option(
    "--final-tolerance",
    default=0.5,
    show_default=True,
    help="Coverage-preserving simplify after the smoothing; 0 disables.",
)
@click.option(
    "--group-column",
    default="nk_fid",
    show_default=True,
    help="Polygon id of the hovedtype map: parts with the same id (cut apart on "
    "tile and grid lines) are one polygon; '' makes every part its own polygon.",
)
@click.option(
    "--keep-column",
    "keep_columns",
    multiple=True,
    default=("nk_fid", "nk_fragment_fid", "metode_klassifisering", "rute_fkid"),
    show_default=True,
    help="Columns of the hovedtype map copied to every piece (repeatable).",
)
@click.option(
    "--temperatures",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Temperatures json (hovedtype + one per LM variable, fitted on the "
    "validation split): _sannsynlighet becomes the calibrated probability "
    "combined over the hovedtype probabilities (p_NA-* columns).",
)
@click.option(
    "--model-source",
    default="metode_klassifisering=predikert",
    show_default=True,
    help="column=value of polygons whose hovedtype comes from the model; elsewhere the hovedtype is taken as given.",
)
@click.option("--workers", default=8, show_default=True)
@click.option("--limit", default=0, help="Process only the first N tiles (testing).")
@click.option(
    "--resume",
    is_flag=True,
    help="Continue an interrupted or failed run in OUTPUT_DIR: tiles that "
    "finished are not run again (both passes). Inputs and parameters must be "
    "those of that run.",
)
@click.pass_context
def lm(
    ctx: click.Context,
    hovedtype: str,
    hovedtype_layer: str,
    hovedtype_column: str,
    lm_raster: str,
    rules: str,
    recipe: str,
    bioklim: str,
    tiles: str,
    tile_id_column: str | None,
    aoi: str | None,
    output_dir: str,
    output: Path,
    merges: tuple[str, ...],
    merged_output: Path | None,
    sigma: float,
    mmu: float,
    margin: float,
    tolerance: float,
    smooth_iterations: int,
    final_tolerance: float,
    group_column: str,
    keep_columns: tuple[str, ...],
    temperatures: str | None,
    model_source: str,
    workers: int,
    limit: int,
    resume: bool,
) -> None:
    """LM levels that may vary within a hovedtype polygon: one layer of
    sub-polygons per LM variable (lm_vm, lm_ki, lm_uf, lm_sv), each a
    partition of the hovedtype polygons, with patches of at least --mmu m2.

    Two passes over the tiles: bioklim zone per hovedtype polygon
    (OUTPUT_DIR/hovedtype_polygons.parquet), then the pieces. Writes OUTPUT
    (and --merged-output), one layer per variable with a QGIS default style,
    the rules table and code lists (nkf_lm_regler[_konservativ].csv,
    nkf_lm_kodelister[_konservativ].csv) and per-tile stats in OUTPUT_DIR.
    """
    if bool(merges) != (merged_output is not None):
        raise click.UsageError("--merge and --merged-output go together")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "options.yaml").write_text(yaml.safe_dump(_plain(ctx.params), sort_keys=False, allow_unicode=True))
    log_path = out / "postprocess_lm.log"
    sink = logger.add(log_path, enqueue=True, level="INFO")
    try:
        _lm(
            hovedtype, hovedtype_layer, hovedtype_column, lm_raster, rules, recipe,
            bioklim, tiles, tile_id_column, aoi, out, output, merges, merged_output,
            sigma, mmu, margin, tolerance, smooth_iterations, final_tolerance,
            group_column or None, keep_columns, temperatures, model_source, workers,
            limit, resume, log_path,
        )  # fmt: skip
    finally:
        logger.remove(sink)


def _plain(value):
    """Options as plain YAML values (as for ``run``)."""
    from naturkart.postprocess.cli import _plain as plain

    return plain(value)


def _lm(
    polygons, polygons_layer, hovedtype_column, lm_raster, rules, recipe, bioklim,
    tiles, tile_id_column, aoi, out, output, merges, merged_output, sigma, mmu,
    margin, tolerance, smooth_iterations, final_tolerance, group_column,
    keep_columns, temperatures, model_source, workers, limit, resume, log_path,
) -> None:  # fmt: skip
    t_all = time.time()
    lm_rules = LMRules.load(Path(rules), Path(recipe))
    try:
        rasters = lm_rasters(Path(lm_raster), lm_rules.levels)
    except (ValueError, FileNotFoundError) as e:
        raise click.UsageError(str(e)) from e
    with rasterio.open(next(iter(rasters.values()))[0]) as src:
        crs = src.crs
    tile_gdf = _lm_tiles(tiles, tile_id_column, aoi, crs, limit)
    cfg = SubpolygonConfig(
        polygons=str(Path(polygons).resolve()),
        layer=polygons_layer,
        hovedtype_column=hovedtype_column,
        rasters=rasters,
        bioklim=str(Path(bioklim).resolve()),
        sigma_m=sigma,
        mmu_m2=mmu,
        margin_m=margin,
        tolerance=tolerance,
        smooth_iterations=smooth_iterations,
        final_tolerance=final_tolerance,
        group_column=group_column,
        keep_columns=(*keep_columns, ZONE_COLUMN, CONFLICT_COLUMN),
        combined=_combined_prob(temperatures, polygons, polygons_layer, model_source),
        merged=MergedLMRules(lm_rules, _parse_merges(merges)) if merges else None,
    )
    # fail now, not after pass 0 over the whole area
    fields = set(pyogrio.read_info(polygons, layer=polygons_layer)["fields"])
    missing = [c for c in cfg.source_columns() if c not in fields]
    if missing:
        raise click.UsageError(f"columns not in {polygons}: {', '.join(missing)}")
    _check_resume_key(
        out,
        {
            "polygons": _file_key(polygons),
            "polygons_layer": polygons_layer,
            "hovedtype_column": hovedtype_column,
            "rasters": {v: [_file_key(p), list(b)] for v, (p, b) in rasters.items()},
            "rules": _file_key(rules),
            "recipe": _file_key(recipe),
            "bioklim": _file_key(bioklim),
            "tiles": _file_key(tiles),
            "tile_id_column": tile_id_column,
            "aoi": _file_key(aoi),
            "limit": limit,
            "sigma": sigma,
            "mmu": mmu,
            "margin": margin,
            "tolerance": tolerance,
            "smooth_iterations": smooth_iterations,
            "final_tolerance": final_tolerance,
            "group_column": group_column,
            "keep_columns": list(keep_columns),
            "temperatures": Path(temperatures).read_text() if temperatures else None,
            "model_source": model_source,
            "merges": list(merges),
        },
        resume,
    )
    logger.info(f"{len(tile_gdf)} tiles, sigma {sigma} m, MMU {mmu} m2, margin {margin} m, workers {workers}")

    # pass 0: zone (and hovedtype probabilities) per polygon
    zone_dir = out / "zone_tiles"
    jobs = [
        (run_zone_tile, row.tile_id, row.geometry.wkb, cfg, lm_rules, str(zone_dir)) for row in tile_gdf.itertuples()
    ]
    zone_done = resume and {str(j[1]) for j in jobs} <= set(_stored_tiles(out / "zone_tile_stats.done.jsonl"))
    _run_lm_tiles(jobs, workers, out, "zone_tile_stats.csv", resume, log_path)
    table_path = out / "hovedtype_polygons.parquet"
    lists = {
        "nkf_lm_regler.csv": (lm_rules, "lookup"),
        "nkf_lm_kodelister.csv": (lm_rules, "codes"),
    }
    if cfg.merged is not None:
        lists["nkf_lm_regler_konservativ.csv"] = (cfg.merged, "lookup")
        lists["nkf_lm_kodelister_konservativ.csv"] = (cfg.merged, "codes")
    if zone_done and table_path.exists() and all((out / n).exists() for n in lists):
        # pass 0 was complete before this run: its table is still valid
        logger.info(f"resume: polygon table {table_path.name} kept")
    else:
        files = sorted(zone_dir.glob("tile_*.parquet"))
        if not files:
            raise click.ClickException(f"no hovedtype polygons in the tiles of {tiles}")

        def read_zone(f: Path) -> gpd.GeoDataFrame:
            d = gpd.read_parquet(f)
            d[OWNER_COLUMN] = f.stem.removeprefix("tile_")
            return d

        with ThreadPoolExecutor(min(workers, 32)) as pool:
            frames = list(
                tqdm(
                    pool.map(read_zone, files),
                    total=len(files),
                    desc="zone tiles",
                    unit="file",
                    leave=False,
                )
            )
        parts = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
        del frames
        # a part whose interior point lies on a tile edge is in each tile there:
        # the first tile (files are sorted by tile id) owns it
        twice = parts.duplicated("fid").to_numpy()
        if twice.any():
            logger.info(
                f"{int(twice.sum()):,} parts on a tile edge were in more than one "
                "tile; each kept once, for its first tile"
            )
            parts = parts[~twice]
        logger.info(f"polygon table of {len(parts):,} parts ...")
        table = polygon_table(parts.set_index("fid"), cfg, lm_rules)
        tmp = table_path.with_suffix(".parquet.tmp")
        table.reset_index().to_parquet(tmp, index=False, row_group_size=100_000)
        tmp.replace(table_path)
        logger.info(
            f"zones: {len(table):,} parts, {table[GROUP_COLUMN].nunique():,} polygons ({time.time() - t_all:.0f}s)"
        )
        kodes = parts[hovedtype_column].dropna().unique()
        for name, (version, kind) in lists.items():
            t = version.lookup_table(kodes) if kind == "lookup" else version.code_lists()
            t.to_csv(out / name, index=False)
        del parts, table
    cfg.polygon_table = str(table_path)

    # pass 1: the pieces
    tiles_dir = out / "tiles"
    jobs = [
        (
            run_lm_subpolygon_tile,
            row.tile_id,
            row.geometry.wkb,
            cfg,
            lm_rules,
            str(tiles_dir),
        )
        for row in tile_gdf.itertuples()
    ]
    results = _run_lm_tiles(jobs, workers, out, resume=resume, log=log_path)
    df = pd.DataFrame(results)
    logger.info(
        f"{len(jobs)} tiles in {time.time() - t_all:.0f}s; {int(df.parts.sum()):,} parts; "
        f"{int(df.get('pair_conflict_px', pd.Series(dtype=int)).sum()):,} pixels "
        "breaking a pair rule"
    )
    targets = {"detailed": (output, lm_rules)}
    if merged_output is not None:
        targets["merged"] = (merged_output, cfg.merged)

    def read_layer(name: str, layer: str, path: Path) -> gpd.GeoDataFrame:
        files = sorted((tiles_dir / name / layer).glob("tile_*.parquet"))
        t0 = time.time()
        gdf = _read_tile_layer(files, min(workers, 16), desc=f"{name} {layer}")
        logger.info(
            f"{name} {layer}: {len(gdf):,} pieces from {len(files):,} tile files "
            f"({time.time() - t0:.0f}s); writing the layer to {path.name} ..."
        )
        return gdf

    for name, (path, version) in targets.items():
        # one layer in memory at a time
        layers = ((layer, read_layer(name, layer, path)) for layer in LAYERS.values())
        write_gpkg_layers(layers, path, layer_styles(version))
    logger.info(f"total {time.time() - t_all:.0f}s")
