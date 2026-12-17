from pathlib import Path

import geopandas as gpd
import pandas as pd
from loguru import logger
from mappings import AR50_TO_NIN3, NIN2_TO_NIN3

HOVEDTYPER = [
    "NA-F",  # vann
    "NA-I",  # is
    "NA-TA01",  # nakent berg
    "NA-TA03",  # arktisk-alpin hei of leside (nin2: fjellhei, leiside og tundra)  # noqa: E501
    "NA-TA04",  # arktisk-alpin grasmark (nin2: fjellgrashei og grastundra)  # noqa: E501
    "NA-TC08",  # snoleie
    "NA-TD01",  # rasmark
    "NA-TD06",  # rabbe
    "NA-TE02",  # aktiv skredmark
    "NA-TE05",  # oppfrysningsmark
    "NA-TG01",  # nakne losmasser (nin2: blokkmark)
    # "NA-V",  # vatmark
    "NA-VA01",  # apen jordvannsmyr
    "NA-VC03",  # grunnkilde (nin2: kaldkilde)
    "NA-VC04",  # vat- og kilde snoleie (nin2: vatsnoleie og snoleiekilde)
]

# FALK
falk_path = "/mnt/s/Projects/19097_Fjellkartlegging_NiN/Original/Sallir/FALK_pilot/Sammenslått_treningsdata_FALK.shp"  # noqa: E501
falk = gpd.read_file(falk_path)
# Split NiN3_Htype into class and name columns
falk[["class", "name"]] = falk["NiN3_Htype"].str.split("_", expand=True)
# Add NA prefix to class if not already present
falk["class"] = falk["class"].apply(
    lambda x: f"NA-{x}" if not x.startswith("NA-") else x
)
# remove special characters like \n from name
falk["name"] = falk["name"].str.replace("\n", "")
# add source
falk["source"] = "FALK"
# remove duplicates
falk = falk.drop_duplicates(subset=["geometry"])
# filter based on HOVEDTYPER
falk = falk[falk["class"].isin(HOVEDTYPER)]
falk = falk[["class", "source", "geometry"]]
falk = falk.reset_index(drop=True)


# SALLIR
root = Path(
    "/mnt/s/Projects/19097_Fjellkartlegging_NiN/Original/Sallir/2D_fototolkning/All"
)
hilde_path = root / "2D_20250124_hilde_labels.gpkg"
kine_path = root / "2D_20250124_kine_labels.gpkg"
geir_path = root / "2D_20241122_geir_labels.gpkg"
bendik_path = root / "2D_20241122_bendik_labels.gpkg"
hilde = gpd.read_file(hilde_path)
kine = gpd.read_file(kine_path)
geir = gpd.read_file(geir_path)
bendik = gpd.read_file(bendik_path)
sallir = pd.concat([hilde, kine, geir, bendik])
sallir["class"] = sallir["H_type"]
sallir = sallir[sallir["class"].isin(HOVEDTYPER)]
sallir["source"] = "SALLIR"
sallir = sallir[["class", "source", "geometry"]]
sallir = sallir.reset_index(drop=True)
sallir = sallir.to_crs(falk.crs)

# MD NIN
md_nin_path = "/mnt/s/Projects/19097_Fjellkartlegging_NiN/Original/Miljodirektoratet/Karleggingenheter_NIN.gdb"  # noqa: E501
md_nin_5k = gpd.read_file(md_nin_path, layer="Naturområder_5K")
md_nin_5k["class"] = md_nin_5k["Hovedtypegruppe"] + md_nin_5k["Hovedtype"].fillna(
    0
).astype(int).astype(str)
md_nin_5k["source"] = "MD_5k"
# Read 20K data
md_nin_20k = gpd.read_file(md_nin_path, layer="Naturområder_20K")
md_nin_20k["class"] = md_nin_20k["Hovedtypegruppe"] + md_nin_20k["Hovedtype"].astype(
    str
)
md_nin_20k["source"] = "MD_20k"
# Convert NiN2 to NiN3 classes using mapping and filter
md_nin_5k.loc[:, "class"] = md_nin_5k["class"].map(NIN2_TO_NIN3)
md_nin_5k = md_nin_5k[md_nin_5k["class"].isin(HOVEDTYPER)]
md_nin_20k.loc[:, "class"] = md_nin_20k["class"].map(NIN2_TO_NIN3)
md_nin_20k = md_nin_20k[md_nin_20k["class"].isin(HOVEDTYPER)]
# Select required columns
md_nin_5k = md_nin_5k[["class", "source", "geometry"]]
md_nin_20k = md_nin_20k[["class", "source", "geometry"]]
# Convert to common CRS
md_nin_5k = md_nin_5k.to_crs(falk.crs)
md_nin_20k = md_nin_20k.to_crs(falk.crs)

# AR50
ar50_path = "/mnt/s/Projects/19097_Fjellkartlegging_NiN/Data/nin3_labels/AR50/ar50_water-ice.gpkg"
ar50 = gpd.read_file(ar50_path)
# Map AR50 artype to NIN3 classes
ar50["class"] = ar50["artype"].map(AR50_TO_NIN3)
# Keep only mapped classes
ar50 = ar50[ar50["class"].isin(HOVEDTYPER)]
ar50["source"] = "AR50"
ar50 = ar50[["class", "source", "geometry"]]
ar50 = ar50.to_crs(falk.crs)

# merge
nin3 = pd.concat([falk, sallir, md_nin_5k, md_nin_20k, ar50])
# filter with fjelloutline
fjelloutline_path = (
    "/mnt/s/Projects/19097_Fjellkartlegging_NiN/GIS/Planlegging/AOI/fjell_simple.gpkg"
)
fjelloutline = gpd.read_file(fjelloutline_path).to_crs(nin3.crs)
nin3 = gpd.sjoin(nin3, fjelloutline.explode(), predicate="intersects", how="inner")[
    nin3.columns
]
nin3 = nin3.drop_duplicates()
# Check and fix geometries
invalid_count = sum(~nin3.geometry.is_valid)
if invalid_count > 0:
    logger.warning(
        f"Found {invalid_count} invalid geometries in nin3 data. Attempting to fix..."
    )
    nin3.geometry = nin3.geometry.make_valid()
    remaining_invalid = sum(~nin3.geometry.is_valid)
    if remaining_invalid > 0:
        logger.error(f"{remaining_invalid} geometries could not be fixed")
    else:
        logger.info("All geometries fixed successfully")
nin3 = nin3.reset_index(drop=True)

# int encoding to one hot encoding
one_hot = pd.get_dummies(nin3["class"], dtype=int)
nin3 = pd.concat([nin3, one_hot], axis=1)

# export
nin3.to_file("nin3_labels_20250128.gpkg", driver="GPKG")

# report
print(nin3["class"].value_counts())
