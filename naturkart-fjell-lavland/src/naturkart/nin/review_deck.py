"""Self-contained HTML deck for an expert review: one slide per review unit.

Each slide shows square panels over the same window: the orthophoto, a hillshade of the DTM with contour lines and
the canopy height. The polygon outline (SVG) and the contour lines are overlays that keys o and c toggle. The bar at
the bottom holds one button per class in the deck, "other" with a hovedtype dropdown, "unsure" and "discard": the
slide's own class records keep, another class a discard with that class as the suggested hovedtype. In a question
review the class buttons give way to the answers: an answer keeps the polygon (a ``discard`` answer discards it) and
is exported as ``qa_choice``. Verdicts stay in the browser's localStorage and leave the deck as a CSV export
(``EXPORT_COLUMNS``) that ``nin review ingest`` reads. Every image is embedded, so the deck works offline.
"""

from __future__ import annotations

import base64
import html
import json
import warnings
from pathlib import Path
from typing import Any

import click
import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter, grey_dilation, zoom
from tqdm import tqdm

from naturkart.nin.codes.lookup_tables import load_nin3_hierarchy, load_nin3_variabel_definitions
from naturkart.nin.review import RELABEL_GROUPS

EXPORT_COLUMNS = (
    "review_unit",
    "class",
    "polygon_ids",
    "qa_choice",
    "qa_verdict",
    "qa_suggested_hovedtype",
    "qa_comment",
    "reviewer",
    "reviewed_at",
    "deck",
    "slide",
)
DECK_OPTION_DEFAULTS: dict[str, Any] = {
    "rgb": None,  # orthophoto (3 bands, uint8)
    "dtm": None,
    "chm": None,  # canopy height in m; optional
    "panel_px": 600,  # largest image side; a coarser raster keeps its own resolution
    "jpeg_quality": 80,
    "margin_m": 60.0,
    "min_side_m": 250.0,
    "chunk": 500,  # slides per deck file
    "sort": "area",  # area: largest first; list_order: the order of select.polygon_list (else of the selection)
}
SORTS = ("area", "list_order")
CHM_MAX_M = 25.0
CONTOUR_M, CONTOUR_INDEX_M = 1.0, 5.0
# canopy height ramp: bare ground dark, shrubs yellow, mature forest dark green
_CHM_ANCHORS = [
    (0.0, (40, 30, 20)),
    (2.0, (215, 200, 90)),
    (8.0, (120, 180, 70)),
    (16.0, (30, 120, 50)),
    (CHM_MAX_M, (5, 60, 30)),
]
CLASS_COLORS = ["#8bc34a", "#ffb74d", "#4fc3f7", "#f06292", "#ce93d8", "#fff176", "#80cbc4", "#ff8a65"]


def deck_options(config: dict[str, Any] | None) -> dict[str, Any]:
    """A review config's ``deck`` block over the defaults, validated."""
    config = dict(config or {})
    unknown = sorted(set(config) - set(DECK_OPTION_DEFAULTS))
    if unknown:
        raise click.ClickException(f"Unknown deck options {unknown}. Valid: {', '.join(DECK_OPTION_DEFAULTS)}")
    options = {**DECK_OPTION_DEFAULTS, **config}
    for key in ("rgb", "dtm"):
        if not options[key]:
            raise click.ClickException(f"deck.{key} is required (a raster path)")
    for key in ("rgb", "dtm", "chm"):
        if options[key] and not Path(options[key]).exists():
            raise click.ClickException(f"deck.{key}: {options[key]} not found")
    if options["sort"] not in SORTS:
        raise click.ClickException(f"deck.sort must be one of {SORTS}, not {options['sort']!r}")
    return options


def nin3_names() -> dict[str, str]:
    """Hovedtypegruppe and hovedtype code -> NiN 3 name."""
    names = {}
    for group, g in load_nin3_hierarchy().items():
        names[group] = g.get("long_name", "")
        names |= {code: ht.get("long_name", "") for code, ht in g.get("hovedtyper", {}).items()}
    return names


def hovedtype_choices() -> dict[str, list[str]]:
    """The codes a reviewer can suggest, per hovedtypegruppe; water masses as the whole group, as combine relabels."""
    return {
        group: [group] if group in RELABEL_GROUPS else list(g.get("hovedtyper", {}))
        for group, g in load_nin3_hierarchy().items()
    }


def _window(geom, margin_m: float, min_side_m: float) -> tuple[float, float, float, float]:
    """Square window (map units) around the polygon."""
    x0, y0, x1, y1 = geom.bounds
    side = max(max(x1 - x0, y1 - y0) * 1.6 + 2 * margin_m, min_side_m)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def _read(src, bbox: tuple[float, ...], bands: list[int], px: int) -> np.ndarray:
    """``bands`` over the square ``bbox`` at the raster's resolution, at most ``px`` pixels a side; nodata as
    NaN in float rasters, 0 in the others."""
    size = int(min(px, max(1, round((bbox[2] - bbox[0]) / abs(src.res[0])))))
    floating = np.issubdtype(np.dtype(src.dtypes[0]), np.floating)
    fill = src.nodata if src.nodata is not None else (np.nan if floating else 0)
    data = src.read(
        bands,
        window=from_bounds(*bbox, transform=src.transform),
        out_shape=(len(bands), size, size),
        boundless=True,
        fill_value=fill,
        resampling=Resampling.average,
    )
    if floating:
        data = data.astype("float32")
        data[~np.isfinite(data) | (data == fill)] = np.nan
    elif src.nodata is not None:
        data[data == src.nodata] = 0
    return data


def _encode(bands: np.ndarray, driver: str, **options) -> str:
    """uint8 bands (count, rows, cols) as a base64 JPEG or PNG."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # not georeferenced
        with MemoryFile() as mem:
            count, rows, cols = bands.shape
            with mem.open(driver=driver, width=cols, height=rows, count=count, dtype="uint8", **options) as dst:
                dst.write(bands)
            return base64.b64encode(mem.read()).decode()


def _hillshade(z: np.ndarray, res: float, az: float = 315, alt: float = 45) -> np.ndarray:
    gy, gx = np.gradient(z, res)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, h = np.radians(az), np.radians(alt)
    return np.clip(np.sin(h) * np.cos(slope) + np.cos(h) * np.sin(slope) * np.cos(a - aspect), 0, 1)


def _contours(z: np.ndarray, px: int) -> np.ndarray:
    """Contour lines of ``z`` as RGBA bands of px x px, transparent off the lines: thin every CONTOUR_M, bold every
    CONTOUR_INDEX_M, drawn at the output size so no line is lost to resampling."""
    zp = zoom(gaussian_filter(z, 1.5), px / z.shape[0], order=1)[:px, :px]

    def edges(step: float) -> np.ndarray:
        level = np.floor(zp / step)
        e = np.zeros(level.shape, bool)
        e[:, 1:] |= level[:, 1:] != level[:, :-1]
        e[1:, :] |= level[1:, :] != level[:-1, :]
        return e

    rgba = np.zeros((4, *zp.shape), np.uint8)
    rgba[:, edges(CONTOUR_M)] = np.array([[170], [80], [20], [140]], np.uint8)
    rgba[:, grey_dilation(edges(CONTOUR_INDEX_M), size=2)] = np.array([[120], [50], [0], [230]], np.uint8)
    return rgba


def _chm_rgb(chm: np.ndarray) -> np.ndarray:
    """Canopy height (m) -> RGB bands via the fixed ramp; nodata black."""
    xs = np.array([a for a, _ in _CHM_ANCHORS])
    cols = np.array([c for _, c in _CHM_ANCHORS], dtype=float)
    v = np.clip(np.nan_to_num(chm, nan=0.0), 0, CHM_MAX_M)
    out = np.stack([np.interp(v, xs, cols[:, i]) for i in range(3)])
    out[:, np.isnan(chm)] = 0
    return out.astype(np.uint8)


def _outline_path(geom, x0: float, y1: float) -> str:
    """SVG path of every ring in metres from the window's top-left corner (holes as extra subpaths)."""
    parts = []
    for poly in getattr(geom, "geoms", [geom]):
        for ring in (poly.exterior, *poly.interiors):
            xs, ys = ring.xy
            parts.append("M" + " L".join(f"{x - x0:.1f} {y1 - y:.1f}" for x, y in zip(xs, ys, strict=True)) + " Z")
    return " ".join(parts)


def _render(geom, sources: dict[str, Any], options: dict[str, Any]) -> tuple[list[tuple], float, str]:
    """The panels of one slide as (caption, image type, base64, contour PNG or None), the window side in metres
    and the outline's SVG path."""
    bbox = _window(geom, options["margin_m"], options["min_side_m"])
    px, quality = int(options["panel_px"]), int(options["jpeg_quality"])
    rgb, dtm = sources["rgb"], sources["dtm"]
    img = _read(rgb, bbox, [1, 2, 3], px).astype(np.uint8)
    panels = [(f"Orthophoto ({abs(rgb.res[0]):g} m)", "jpeg", _encode(img, "JPEG", QUALITY=quality), None)]
    z = _read(dtm, bbox, [1], px)[0]
    z = np.nan_to_num(z, nan=float(np.nanmean(z)) if np.isfinite(z).any() else 0.0)
    res = (bbox[2] - bbox[0]) / z.shape[0]
    shade = (_hillshade(z, res) * 255).astype(np.uint8)[None]
    panels.append(
        (
            f"Hillshade of the DTM (light from the northwest), contours {CONTOUR_M:g} m (bold {CONTOUR_INDEX_M:g} m)",
            "jpeg",
            _encode(shade, "JPEG", QUALITY=quality),
            _encode(_contours(z, px), "PNG", ZLEVEL=9),
        )
    )
    if "chm" in sources:
        chm = _read(sources["chm"], bbox, [1], px)[0]
        panels.append(
            (f"Canopy height (0-{CHM_MAX_M:.0f} m)", "jpeg", _encode(_chm_rgb(chm), "JPEG", QUALITY=quality), None)
        )
    return panels, bbox[2] - bbox[0], _outline_path(geom, bbox[0], bbox[3])


def _esc(value: Any) -> str:
    return html.escape("" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value))


def _area(m2: float) -> str:
    return f"{m2:,.0f} m²" if m2 < 1e4 else f"{m2 / 1e4:,.2f} ha"


def _slide(n: int, total: int, unit: Any, panels: list[tuple], side: float, path: str, meta: list, color: str) -> str:
    figures = []
    for caption, mime, b64, overlay in panels:
        over = f'<img class="ct" src="data:image/png;base64,{overlay}">' if overlay else ""
        figures.append(
            f"<figure><figcaption>{_esc(caption)}</figcaption>"
            f'<div class="pane"><div class="zw"><img src="data:image/{mime};base64,{b64}">{over}'
            f'<svg class="ol" viewBox="0 0 {side:.1f} {side:.1f}" preserveAspectRatio="none">'
            f'<path d="{path}" class="ol-red"/><path d="{path}" class="ol-white"/></svg></div></div></figure>'
        )
    aside = "".join(f'<div class="kv"><span>{_esc(k)}</span><b>{v}</b></div>' for k, v in meta)
    cls = _esc(unit["class"])
    return (
        f'<section class="slide" id="s{n}" data-id="{int(unit["review_unit"])}" data-cls="{cls}" '
        f'data-pids="{_esc(unit["polygon_ids"])}"><header><span class="num">{n}/{total}</span> '
        f'<span class="cls" style="color:{color}">{cls}</span> <span class="name">{_esc(unit["class_name"])}</span> '
        f'<span class="badge" id="badge{n}"></span></header><div class="body"><aside class="meta">{aside}</aside>'
        f'<div class="row" style="--cols:{len(figures)}">{"".join(figures)}</div></div></section>'
    )


def build_deck(
    units: gpd.GeoDataFrame,
    deck: str,
    title: str,
    info_columns: list[str],
    options: dict[str, Any],
    path: Path,
    question: dict[str, Any] | None = None,
) -> int:
    """Render ``units`` (one row per slide, in slide order) into the deck file ``path``; returns its size in bytes.

    Expected columns: review_unit, class, class_name, polygon_ids, dataset_id, source_batch and the
    ``info_columns`` shown on each slide. With ``question`` (see :func:`naturkart.nin.review.review_question`) the
    buttons are its answers instead of the classes."""
    names = nin3_names()
    sources = {key: rasterio.open(options[key]) for key in ("rgb", "dtm", "chm") if options[key]}
    try:
        g = units.to_crs(sources["rgb"].crs.to_wkt())
        epsg = g.crs.to_epsg()
        centroids = g.geometry.centroid
        to_wgs84 = Transformer.from_crs(g.crs, "EPSG:4326", always_xy=True)
        palette = {c: CLASS_COLORS[i % len(CLASS_COLORS)] for i, c in enumerate(sorted(g["class"].unique()))}
        slides = []
        for n, (i, unit) in enumerate(tqdm(g.iterrows(), total=len(g), desc=deck, leave=False), start=1):
            panels, side, outline = _render(unit.geometry, sources, options)
            x, y = centroids[i].x, centroids[i].y
            lon, lat = to_wgs84.transform(x, y)
            ids = unit["polygon_ids"].split(";")
            meta = [
                ("Review unit", f"{int(unit['review_unit'])} ({len(ids)} polygon{'s' if len(ids) > 1 else ''})"),
                ("Area", _area(unit.geometry.area)),
                ("Coordinates", f"E {x:,.0f} N {y:,.0f} (EPSG:{epsg})<br>{lat:.5f}, {lon:.5f} (WGS84)"),
                ("Dataset", f"{_esc(unit['dataset_id'])}<br><small>{_esc(unit['source_batch'])}</small>"),
                *[(c, _esc(unit[c]) or "-") for c in info_columns],
                ("Polygon ids", "<br>".join(f"<small>{_esc(p)}</small>" for p in ids)),
            ]
            slides.append(_slide(n, len(g), unit, panels, side, outline, meta, palette[unit["class"]]))
    finally:
        for src in sources.values():
            src.close()
    classes = sorted(g["class"].unique())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_deck_html(title, deck, slides, classes, names, question), encoding="utf-8")
    return path.stat().st_size


def _deck_html(
    title: str,
    deck: str,
    slides: list[str],
    classes: list[str],
    names: dict[str, str],
    question: dict[str, Any] | None = None,
) -> str:
    if question:
        variabel, classes = question["variabel"], question["buttons"]
        tips = {a: f"{variabel} {', '.join(sorted(v))}" for a, v in question["answers"].items()}
        texts = {a: _esc(a) + (" (discard)" if a in question["discard_answers"] else "") for a in classes}
        label = load_nin3_variabel_definitions()[variabel].get("navn", "")
        lead = f'<span class="q" title="{_esc(label)}">{_esc(variabel)}?</span>'
    else:
        tips, texts, lead = names, {c: f"{_esc(c)} {_esc(names.get(c, ''))}" for c in classes}, ""
    buttons = lead + "".join(
        f'<button class="v" data-val="{_esc(c)}" title="{_esc(tips.get(c, ""))}" onclick="choose(this.dataset.val)">'
        f"{f'<kbd>{i + 1}</kbd>' if i < 9 else ''}{texts[c]}</button>"
        for i, c in enumerate(classes)
    )
    groups = "".join(
        f'<optgroup label="{_esc(group)} {_esc(names.get(group, ""))}">'
        + "".join(f'<option value="{_esc(c)}">{_esc(c)} {_esc(names.get(c, ""))}</option>' for c in codes)
        + "</optgroup>"
        for group, codes in hovedtype_choices().items()
    )
    nav = (
        '<nav><div class="grp">'
        f"{buttons}"
        '<select class="sug" onchange="if(this.value) setRec(cur,{choice:\'other\',sug:this.value})" '
        f'title="another hovedtype"><option value="">other …</option>{groups}</select>'
        '<button class="v unsure" data-val="unsure" onclick="choose(\'unsure\')"><kbd>u</kbd>unsure</button>'
        '<button class="v discard" data-val="discard" onclick="choose(\'discard\')" '
        'title="no one clear class (e.g. too mixed)"><kbd>d</kbd>discard</button>'
        '<input class="cmt" type="text" size="16" placeholder="comment" '
        'onchange="setRec(cur,{comment:this.value})"></div>'
        '<div class="grp"><button onclick="go(-1)" title="previous slide">◀</button>'
        '<input id="pos" type="text" inputmode="numeric" title="slide number: type and press Enter" '
        "onkeydown=\"if(event.key==='Enter'){const v=parseInt(this.value); if(v) show(v); this.blur();}\">"
        f'<span id="tot">/ {len(slides)}</span><button onclick="go(1)" title="next slide">▶</button>'
        '<button onclick="toggleOv()" title="all slides at a glance (g)">overview</button>'
        '<label><input type="checkbox" id="onlyopen" onchange="show(cur)"> unreviewed only</label>'
        '<input id="reviewer" placeholder="reviewer" onchange="setReviewer(this.value)">'
        '<span id="prog"></span><button onclick="exportCsv()">export</button>'
        '<button onclick="toggleHelp()" title="keys (?)">?</button></div></nav>'
        '<div id="help"><b>Keys</b><br><kbd>1</kbd>-<kbd>9</kbd> choose a class, <kbd>u</kbd> unsure, '
        "<kbd>d</kbd> discard<br><kbd>←</kbd> <kbd>→</kbd> previous / next, <kbd>Home</kbd> "
        "<kbd>End</kbd> first / last<br><kbd>g</kbd> overview of all slides, <kbd>Esc</kbd> closes<br>"
        "<kbd>o</kbd> outline on / off, <kbd>c</kbd> contour lines on / off<br>"
        "on a panel: scroll to zoom, drag to pan, double-click to reset</div>"
    )
    js = _JS % {
        "n": len(slides),
        "deck": json.dumps(deck),
        "classes": json.dumps(classes),
        "columns": json.dumps(EXPORT_COLUMNS),
        "question": json.dumps(bool(question)),
        "discards": json.dumps(question["discard_answers"] if question else []),
    }
    return (
        f'<!doctype html><html><head><meta charset="utf-8"><title>{_esc(title)}</title>'
        f"<style>{_CSS}</style></head><body>{''.join(slides)}"
        '<div id="ov"><div class="ovh">Click a slide to open it (g / Esc closes) '
        '<i class="open"></i>open<i class="keep"></i>keep<i class="discard"></i>discard'
        '<i class="unsure"></i>unsure</div></div>'
        f"{nav}<script>{js}</script></body></html>"
    )


_CSS = """
body{margin:0;--navh:48px;padding-bottom:var(--navh);font-family:system-ui,sans-serif;background:#111;color:#eee}
.slide{display:none;padding:8px 24px} .slide.active{display:block}
header{display:flex;gap:14px;align-items:baseline;margin-bottom:6px;flex-wrap:wrap} .num{font-size:13px;color:#aaa}
.cls{font-size:20px;font-weight:600} .name{color:#ccc;font-size:16px}
.badge{font-size:15px;font-weight:700;padding:3px 10px;border-radius:4px} .badge.keep{background:#1b5e20}
.badge.discard{background:#7f1d1d} .badge.unsure{background:#4a4a1a}
.body{display:flex;gap:18px;align-items:flex-start}
aside.meta{flex:0 0 230px;font-size:13px;padding-top:4px} .kv{margin-bottom:9px}
.kv span{display:block;color:#9ad;font-weight:600} .kv b{font-weight:400;word-break:break-word} .kv small{color:#999}
.row{flex:1;display:grid;grid-template-columns:repeat(var(--cols),minmax(0,1fr));gap:12px;
  max-width:calc(var(--cols)*(100vh - 110px - var(--navh)) + 12px*(var(--cols) - 1))}
figure{margin:0;min-width:0;text-align:center}
figcaption{font-size:13px;line-height:16px;color:#bbb;margin-bottom:3px;min-height:32px;display:flex;
  align-items:flex-end;justify-content:center}
.pane{position:relative;display:inline-block;line-height:0;width:100%;overflow:hidden;cursor:zoom-in}
.zw{position:relative;transform-origin:0 0}
.pane img{width:100%;aspect-ratio:1/1;height:auto;display:block;border:1px solid #333;background:#000}
.pane img.ct{position:absolute;left:0;top:0;border-color:transparent;background:none;pointer-events:none}
.ol{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}
.ol path{fill:none;vector-effect:non-scaling-stroke} .ol-red{stroke:#ff2a2a;stroke-width:2.4px}
.ol-white{stroke:#fff;stroke-width:0.8px}
body.hideol .ol{display:none} body.hidect .ct{display:none}
nav{position:fixed;bottom:0;left:0;right:0;background:#1b1b1b;padding:6px 16px;display:flex;gap:6px 24px;
  flex-wrap:wrap;justify-content:space-between;align-items:center;font-size:14px;border-top:1px solid #333}
nav .grp{display:flex;flex-wrap:wrap;gap:6px 9px;align-items:center}
nav select.sug{width:170px} nav .q{color:#9ad;font-weight:700}
#help{display:none;position:fixed;right:16px;bottom:calc(var(--navh) + 6px);background:#222;border:1px solid #555;
  padding:10px 14px;font-size:13px;line-height:1.6;z-index:11} #help.open{display:block} #help kbd{color:#9ad}
nav label{color:#ccc} nav input,nav select{background:#222;color:#eee;border:1px solid #555;padding:5px}
#reviewer{width:90px} #prog{color:#8bc34a} #pos{width:46px;text-align:right} #tot{color:#aaa}
button{background:#333;color:#eee;border:1px solid #555;padding:6px 14px;cursor:pointer;font-size:14px}
button.v{padding:7px 12px;border:2px solid transparent;background:#1e3a5f}
button.v.unsure{background:#4a4a1a} button.v.discard{background:#5a1f1f}
button.v.on{border-color:#fff;box-shadow:0 0 0 2px #fff4} button.v kbd{color:#9ad;font-weight:700;margin-right:6px}
#ov{position:fixed;top:0;left:0;right:0;bottom:var(--navh);background:#111e;overflow:auto;padding:16px 24px;
  display:none;flex-wrap:wrap;gap:4px;align-content:flex-start;z-index:10} #ov.open{display:flex}
#ov .ovh{flex-basis:100%;color:#ccc;font-size:14px;margin-bottom:8px}
#ov .ovh i{display:inline-block;width:12px;height:12px;margin:0 4px 0 12px;vertical-align:-1px}
.sq{width:46px;height:30px;padding:0;font-size:12px;background:#333;border:1px solid #555}
.sq.keep,#ov i.keep{background:#1b5e20} .sq.discard,#ov i.discard{background:#7f1d1d}
.sq.unsure,#ov i.unsure{background:#4a4a1a} #ov i.open{background:#333} .sq.cur{outline:2px solid #fff}
"""

# A slide's record in localStorage is {choice, sug, comment, ts}; choice is a class (a question deck: an answer),
# 'other' (sug holds the hovedtype), 'unsure' or 'discard'. The verdict is derived from it on paint and export.
_JS = """
const N=%(n)d, DECK=%(deck)s, KEY='naturkart-review:'+DECK, CLASSES=%(classes)s, COLUMNS=%(columns)s; let cur=1;
const QUESTION=%(question)s, DISCARDS=%(discards)s;
function load(){ try{ return JSON.parse(localStorage.getItem(KEY)||'{}'); }catch(e){ return {}; } }
function save(d){ try{ localStorage.setItem(KEY,JSON.stringify(d)); }catch(e){ alert('Could not save the verdict (browser storage blocked). Export often.'); } }
function rec(n){ return load()[n]||{}; }
function setRec(n,upd){ const d=load(); d[n]=Object.assign(d[n]||{},upd,{ts:new Date().toISOString()}); save(d); paint(n); progress(); }
function choose(v){ setRec(cur,{choice:v}); }
function getReviewer(){ try{ return localStorage.getItem('naturkart-review:reviewer')||''; }catch(e){ return ''; } }
function setReviewer(v){ try{ localStorage.setItem('naturkart-review:reviewer',v); }catch(e){} }
function derive(n,r){ if(!r.choice) return null; const own=document.getElementById('s'+n).dataset.cls;
  if(r.choice==='unsure'||r.choice==='discard') return {verdict:r.choice,sug:''};
  if(QUESTION) return r.choice==='other'?{verdict:'discard',sug:r.sug||''}:{verdict:DISCARDS.includes(r.choice)?'discard':'keep',sug:''};
  const c=r.choice==='other'?(r.sug||''):r.choice;
  return c===own?{verdict:'keep',sug:''}:{verdict:'discard',sug:c}; }
function paint(n){ const r=rec(n), dv=derive(n,r), nav=document.querySelector('nav');
  nav.querySelectorAll('button.v').forEach(b=>b.classList.toggle('on',!!r.choice&&b.dataset.val===r.choice));
  nav.querySelector('.sug').value=r.choice==='other'?(r.sug||''):''; nav.querySelector('.cmt').value=r.comment||'';
  const bd=document.getElementById('badge'+n); bd.className='badge'+(dv?' '+dv.verdict:'');
  bd.textContent=!dv?'':QUESTION&&CLASSES.includes(r.choice)?(dv.verdict==='keep'?'\\u2713 ':'\\u2717 ')+r.choice:
    dv.verdict==='keep'?'\\u2713 keep':dv.verdict==='unsure'?'? unsure':'\\u2717 discard'+(dv.sug?' \\u2192 '+dv.sug:''); }
function progress(){ const done=Object.values(load()).filter(r=>r.choice).length;
  document.getElementById('prog').textContent=done+' / '+N+' reviewed';
  if(done===N&&!window._doneNotice){ window._doneNotice=1; setTimeout(()=>alert('All slides reviewed: remember to export the verdicts (CSV).'),200); } }
function show(n){ cur=Math.max(1,Math.min(N,n)); document.querySelectorAll('.slide').forEach(s=>s.classList.remove('active'));
  document.getElementById('s'+cur).classList.add('active'); paint(cur); document.getElementById('pos').value=cur; window.scrollTo(0,0); }
function toggleOv(open){ const ov=document.getElementById('ov'); if(open===undefined) open=!ov.classList.contains('open');
  ov.classList.toggle('open',open); if(!open) return;
  if(!ov.querySelector('.sq')){ let h=''; for(let n=1;n<=N;n++) h+='<button class="sq" data-n="'+n+'" onclick="jump('+n+')">'+n+'</button>'; ov.insertAdjacentHTML('beforeend',h); }
  const d=load(); ov.querySelectorAll('.sq').forEach(b=>{ const n=+b.dataset.n, dv=derive(n,d[n]||{}); b.className='sq'+(dv?' '+dv.verdict:'')+(n===cur?' cur':''); }); }
function jump(n){ toggleOv(false); show(n); }
function toggleHelp(open){ const h=document.getElementById('help'); h.classList.toggle('open',open===undefined?!h.classList.contains('open'):open); }
function go(d){ let n=cur+d; if(document.getElementById('onlyopen').checked){ while(n>=1&&n<=N&&rec(n).choice) n+=d; if(n<1||n>N) return; } show(n); }
function toggleClass(c){ const off=document.body.classList.toggle(c); try{ localStorage.setItem('naturkart-review:'+c,off?'1':''); }catch(e){} }
function exportCsv(){ const d=load(), reviewer=getReviewer(), rows=[COLUMNS];
  for(let n=1;n<=N;n++){ const r=d[n]; if(!r||!r.choice) continue; const el=document.getElementById('s'+n), dv=derive(n,r);
    rows.push([el.dataset.id,el.dataset.cls,el.dataset.pids,r.choice,dv.verdict,dv.sug,r.comment||'',reviewer,r.ts||'',DECK,n]); }
  const csv=rows.map(r=>r.map(v=>'"'+String(v).replace(/"/g,'""')+'"').join(',')).join(String.fromCharCode(10));
  const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  a.download=DECK+'_verdicts_'+(reviewer.replace(/[^A-Za-z0-9]+/g,'_')||'anon')+'_'+new Date().toISOString().slice(0,10)+'.csv'; a.click(); }
document.addEventListener('keydown',e=>{ if(e.target.tagName==='INPUT'||e.target.tagName==='SELECT') return;
  if(e.key==='ArrowRight'||e.key==='PageDown') go(1); if(e.key==='ArrowLeft'||e.key==='PageUp') go(-1);
  if(e.key==='Home') show(1); if(e.key==='End') show(N); if(e.key==='g') toggleOv(); if(e.key==='?') toggleHelp();
  if(e.key==='Escape'){ toggleOv(false); toggleHelp(false); } if(e.key==='o') toggleClass('hideol'); if(e.key==='c') toggleClass('hidect');
  if(e.key==='u') choose('unsure'); if(e.key==='d') choose('discard');
  const k=parseInt(e.key); if(k>=1&&k<=Math.min(9,CLASSES.length)) choose(CLASSES[k-1]); });
// zoom and pan, the same on every panel of a slide so they keep showing the same ground
const Z={};
function zoomOf(n){ return Object.assign({s:1,x:0,y:0},Z[n]); }
function setZoom(n,z){ z.s=Math.min(16,Math.max(1,z.s)); z.x=Math.min(0,Math.max(1-z.s,z.x)); z.y=Math.min(0,Math.max(1-z.s,z.y)); Z[n]=z;
  document.querySelectorAll('#s'+n+' .zw').forEach(w=>{ w.style.transform='translate('+(z.x*100)+'%%,'+(z.y*100)+'%%) scale('+z.s+')'; }); }
document.addEventListener('wheel',e=>{ const p=e.target.closest('.pane'); if(!p) return; e.preventDefault();
  const z=zoomOf(cur), b=p.getBoundingClientRect(), fx=(e.clientX-b.left)/b.width, fy=(e.clientY-b.top)/b.height, s=z.s*(e.deltaY<0?1.25:0.8);
  setZoom(cur,{s:s,x:fx-(fx-z.x)/z.s*s,y:fy-(fy-z.y)/z.s*s}); },{passive:false});
let drag=null;
document.addEventListener('mousedown',e=>{ const p=e.target.closest('.pane'); if(!p||e.button!==0) return; e.preventDefault();
  const b=p.getBoundingClientRect(); drag={x:e.clientX,y:e.clientY,w:b.width,h:b.height,z:zoomOf(cur)}; });
document.addEventListener('mousemove',e=>{ if(drag) setZoom(cur,{s:drag.z.s,x:drag.z.x+(e.clientX-drag.x)/drag.w,y:drag.z.y+(e.clientY-drag.y)/drag.h}); });
document.addEventListener('mouseup',()=>{ drag=null; });
document.addEventListener('dblclick',e=>{ if(e.target.closest('.pane')) setZoom(cur,{s:1,x:0,y:0}); });
function fitNav(){ document.body.style.setProperty('--navh',(document.querySelector('nav').offsetHeight+4)+'px'); }
window.addEventListener('resize',fitNav); fitNav();
document.getElementById('reviewer').value=getReviewer();
['hideol','hidect'].forEach(c=>{ try{ if(localStorage.getItem('naturkart-review:'+c)) document.body.classList.add(c); }catch(e){} });
progress(); show(1);
"""
