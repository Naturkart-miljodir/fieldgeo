"""QGIS ``.qml`` sidecars for a class system.

Three styles:

* :func:`build_raster_qml` - a paletted style for a single-band integer raster,
  matching the ``_class`` output of ``naturkart predict``.
* :func:`build_vector_qml` - a categorized-symbol style for a polygon layer,
  matching the ``class_id`` column written by ``naturkart postprocess``.
* :func:`build_lm_qml` - a categorized style for an ordered LM variable: one
  colour per level along a light-to-dark ramp, "no value" hatched (stored in
  the LM GeoPackages by ``naturkart postprocess-lm``).

QGIS auto-loads ``<basename>.qml`` next to ``<basename>.tif`` or
``<basename>.gpkg``, so either sidecar applies itself on open.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from naturkart.class_systems import ClassEntry

_DOCTYPE = "<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"


def _hex(rgba: tuple[int, int, int, int]) -> str:
    r, g, b, _ = rgba
    return f"#{r:02x}{g:02x}{b:02x}"


def build_raster_qml(entries: list[ClassEntry]) -> str:
    """Paletted renderer: one palette entry per class index."""
    qgis = ET.Element(
        "qgis",
        attrib={"version": "3.34", "styleCategories": "AllStyleCategories"},
    )
    pipe = ET.SubElement(qgis, "pipe")
    ET.SubElement(pipe, "provider").set("resampling", "false")
    rr = ET.SubElement(
        pipe,
        "rasterrenderer",
        attrib={
            "band": "1",
            "type": "paletted",
            "opacity": "1",
            "alphaBand": "-1",
            "nodataColor": "",
        },
    )
    palette = ET.SubElement(rr, "colorPalette")
    for e in entries:
        ET.SubElement(
            palette,
            "paletteEntry",
            attrib={
                "value": str(e.idx),
                "color": _hex(e.color),
                "alpha": str(e.color[3]),
                "label": e.name,
            },
        )
    ET.SubElement(rr, "colorramp", attrib={"name": "[source]", "type": "randomcolors"})
    ET.SubElement(pipe, "rasterresampler", attrib={"maxOversampling": "2"})
    ET.SubElement(qgis, "blendMode").text = "0"
    ET.indent(qgis)
    return _DOCTYPE + ET.tostring(qgis, encoding="unicode")


def build_vector_qml(entries: list[ClassEntry], attribute: str) -> str:
    """Categorized-symbol renderer keyed on an integer class attribute.

    A polygon layer needs a completely different renderer from a paletted
    raster, so this shares only the class system, not the XML.
    """
    qgis = ET.Element("qgis", attrib={"version": "3.34", "styleCategories": "Symbology"})
    r = ET.SubElement(
        qgis,
        "renderer-v2",
        attrib={
            "type": "categorizedSymbol",
            "attr": attribute,
            "forceraster": "0",
            "symbollevels": "0",
            "enableorderby": "0",
            "referencescale": "-1",
        },
    )
    categories = ET.SubElement(r, "categories")
    symbols = ET.SubElement(r, "symbols")
    for n, e in enumerate(entries):
        ET.SubElement(
            categories,
            "category",
            attrib={
                "value": str(e.idx),
                "symbol": str(n),
                "label": f"{e.idx} {e.name}",
                "render": "true",
                "type": "long",
            },
        )
        symbol = ET.SubElement(
            symbols,
            "symbol",
            attrib={
                "type": "fill",
                "name": str(n),
                "alpha": "1",
                "clip_to_extent": "1",
                "force_rhr": "0",
            },
        )
        layer = ET.SubElement(
            symbol,
            "layer",
            attrib={"class": "SimpleFill", "locked": "0", "pass": "0", "enabled": "1"},
        )
        opts = ET.SubElement(layer, "Option", attrib={"type": "Map"})
        r8, g8, b8, a8 = e.color
        for name, value in (
            ("color", f"{r8},{g8},{b8},{a8}"),
            ("outline_color", "35,35,35,255"),
            ("outline_style", "solid"),
            ("outline_width", "0.06"),
            ("outline_width_unit", "MM"),
            ("style", "solid"),
            ("joinstyle", "bevel"),
        ):
            ET.SubElement(
                opts,
                "Option",
                attrib={"name": name, "type": "QString", "value": value},
            )
    ET.indent(qgis)
    return _DOCTYPE + ET.tostring(qgis, encoding="unicode")


# ------------------------------------------------------------------ LM layers
# light -> dark end of each LM variable's ramp
LM_RAMPS = {
    "LM-UF": ((254, 224, 210), (165, 15, 21)),  # red
    "LM-VM": ((222, 235, 247), (8, 69, 148)),  # blue
    "LM-KI": ((199, 233, 192), (0, 109, 44)),  # green
    "LM-SV": ((240, 240, 240), (37, 37, 37)),  # grey
}
NO_VALUE_LABEL = "ingen verdi"


def _options(parent, values: dict[str, str]) -> None:
    opts = ET.SubElement(parent, "Option", attrib={"type": "Map"})
    for name, value in values.items():
        ET.SubElement(opts, "Option", attrib={"name": name, "type": "QString", "value": value})


def _symbol(symbols, name: str, kind: str = "fill"):
    return ET.SubElement(
        symbols,
        "symbol",
        attrib={
            "type": kind,
            "name": name,
            "alpha": "1",
            "clip_to_extent": "1",
            "force_rhr": "0",
        },
    )


def _symbol_layer(symbol, cls: str):
    return ET.SubElement(
        symbol,
        "layer",
        attrib={"class": cls, "locked": "0", "pass": "0", "enabled": "1"},
    )


def _fill_options(color: str, style: str) -> dict[str, str]:
    return {
        "color": color,
        "outline_color": "35,35,35,255",
        "outline_style": "solid",
        "outline_width": "0.06",
        "outline_width_unit": "MM",
        "style": style,
        "joinstyle": "bevel",
    }


def _hatch_symbol(symbols, name: str) -> None:
    """Transparent with grey diagonal hatching and a thin outline."""
    symbol = _symbol(symbols, name)
    _options(_symbol_layer(symbol, "SimpleFill"), _fill_options("0,0,0,0", "no"))
    hatch = _symbol_layer(symbol, "LinePatternFill")
    _options(hatch, {"angle": "45", "distance": "1.5", "distance_unit": "MM"})
    line = _symbol(hatch, "@" + name + "@1", "line")
    _options(
        _symbol_layer(line, "SimpleLine"),
        {
            "line_color": "130,130,130,255",
            "line_width": "0.2",
            "line_width_unit": "MM",
            "line_style": "solid",
        },
    )


def build_lm_qml(variable: str, attribute: str, levels: list[str]) -> str:
    """Categorized style for an LM variable's code column: level ``i`` (code
    ``i``, label ``"i: <level>"``) coloured along the variable's light-to-dark
    ramp in level order; every other value, i.e. no value, transparent and
    hatched."""
    light, dark = LM_RAMPS[variable]
    qgis = ET.Element("qgis", attrib={"version": "3.34", "styleCategories": "Symbology"})
    r = ET.SubElement(
        qgis,
        "renderer-v2",
        attrib={
            "type": "categorizedSymbol",
            "attr": attribute,
            "forceraster": "0",
            "symbollevels": "0",
            "enableorderby": "0",
            "referencescale": "-1",
        },
    )
    categories = ET.SubElement(r, "categories")
    symbols = ET.SubElement(r, "symbols")
    k = len(levels)
    for i, level in enumerate(levels):
        t = i / (k - 1) if k > 1 else 1.0
        r8, g8, b8 = (round(a + (b - a) * t) for a, b in zip(light, dark, strict=True))
        ET.SubElement(
            categories,
            "category",
            attrib={
                "value": str(i),
                "symbol": str(i),
                "label": f"{i}: {level}",
                "render": "true",
                "type": "long",
            },
        )
        _options(
            _symbol_layer(_symbol(symbols, str(i)), "SimpleFill"),
            _fill_options(f"{r8},{g8},{b8},255", "solid"),
        )
    # an empty value is QGIS's "all other values" category (covers NULL)
    ET.SubElement(
        categories,
        "category",
        attrib={
            "value": "",
            "symbol": str(k),
            "label": NO_VALUE_LABEL,
            "render": "true",
            "type": "string",
        },
    )
    _hatch_symbol(symbols, str(k))
    ET.indent(qgis)
    return _DOCTYPE + ET.tostring(qgis, encoding="unicode")
