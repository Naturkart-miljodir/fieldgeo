"""The output schema every harmonized dataset conforms to (resources/merged_schema.yaml)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

from naturkart.nin.utils import SURVEY_DATE_DTYPE

SCHEMA_FILE = Path(__file__).parent / "resources" / "merged_schema.yaml"


@lru_cache(maxsize=1)
def load_schema() -> dict:
    """The whole schema file: output_schema, nin_standardization and crs."""
    with open(SCHEMA_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_output_schema() -> dict[str, dict]:
    return load_schema().get("output_schema", {})


_NULL_BY_TYPE = {
    "float": np.nan,
    "datetime": pd.NaT,
    "boolean": False,
}


def _as_str(value: object) -> str | None:
    return None if value is None else str(value)


# A bare pd.NaT column is naive datetime64[ns] and would concat with the tz-aware
# dates of other datasets as object dtype, so datetime nulls need an explicit dtype.
_DTYPE_BY_TYPE = {"datetime": SURVEY_DATE_DTYPE}


def conform_to_output_schema(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Ensure every output_schema column exists, in schema order.

    Missing columns are added with a typed null (NaN for floats, NaT for
    datetimes, None otherwise); string columns are coerced to str / None;
    extra columns are kept after the schema columns.
    """
    result_gdf = gdf.copy()
    schema = _load_output_schema()
    for column, spec in schema.items():
        if column in result_gdf.columns:
            if spec.get("type") == "string":
                values = result_gdf[column]
                result_gdf[column] = values.astype(object).where(values.notna(), None).map(_as_str)
            continue
        dtype = _DTYPE_BY_TYPE.get(spec.get("type"))
        if dtype is None:
            result_gdf[column] = _NULL_BY_TYPE.get(spec.get("type"), None)
        else:
            result_gdf[column] = pd.Series(pd.NaT, index=result_gdf.index, dtype=dtype)
    extras = [col for col in result_gdf.columns if col not in schema]
    return result_gdf[list(schema) + extras]
