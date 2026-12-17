import geopandas as gpd
import pandas as pd

HOVEDTYPER = [
    "F",  # vann
    "I1",  # is
    "T1",  # nakent berg
    "T3",  # fjellhei, leiside og tundra
    "T7",  # snoleie
    "T13",  # rasmark
    "T14",  # rabbe
    "T17",  # aktiv skredmark
    "T19",  # oppfrysningsmark
    "T22",  # fjellgrashei og grastundra
    "T27",  # blokkmark
    "V1",  # apen jordvannsmyr
    "V4",  # kaldkilde
    "V6",  # vatsnoleie og snoleiekilde
]

# FALK felt
falk_felt_path = "/mnt/s/Projects/19097_Fjellkartlegging_NiN/Refereransedata/FALK_pilot/Trollheiem_feltdata_203093146_select_exact_attributes.shp"  # noqa: E501
falk_felt = gpd.read_file(falk_felt_path)
# filter based on HOVEDTYPER
falk_felt["class"] = falk_felt["Hvtp_c_Ran"]
falk_felt["source"] = "FALK_felt"
falk_felt = falk_felt[falk_felt["class"].isin(HOVEDTYPER)]

# FALK RS
falk_rs_path = "/mnt/s/Projects/19097_Fjellkartlegging_NiN/Refereransedata/FALK_pilot/Theimen_Esand_troms_treningsdata.shp"  # noqa: E501
falk_rs = gpd.read_file(falk_rs_path)
# filter based on HOVEDTYPER
falk_rs["class"] = falk_rs["Hovedtype"]
falk_rs["source"] = "FALK_rs"
falk_rs = falk_rs[falk_rs["class"].isin(HOVEDTYPER)]

# MD NIN
md_nin_path = "/mnt/s/Projects/19097_Fjellkartlegging_NiN/Refereransedata/Miljodirektoratet/Karleggingenheter_NIN.gdb"  # noqa: E501
md_nin_5k = gpd.read_file(md_nin_path, layer="Naturområder_5K")
md_nin_5k["class"] = md_nin_5k["Hovedtypegruppe"] + md_nin_5k[
    "Hovedtype"
].fillna(0).astype(int).astype(str)
md_nin_5k["source"] = "MD_5k"
md_nin_5k = md_nin_5k[md_nin_5k["class"].isin(HOVEDTYPER)]

md_nin_20k = gpd.read_file(md_nin_path, layer="Naturområder_20K")
md_nin_20k["class"] = md_nin_20k["Hovedtypegruppe"] + md_nin_20k[
    "Hovedtype"
].astype(str)
md_nin_20k["source"] = "MD_20k"
md_nin_20k = md_nin_20k[md_nin_20k["class"].isin(HOVEDTYPER)]

# merge all
falk = pd.concat([falk_felt, falk_rs, md_nin_5k, md_nin_20k])
falk = falk[["class", "source", "geometry"]]
falk = falk.reset_index(drop=True)

# int encoding to one hot encoding
one_hot = pd.get_dummies(falk["class"], dtype=int)
falk = pd.concat([falk, one_hot], axis=1)

# export per source
for source in falk["source"].unique():
    falk[falk["source"] == source].to_file(
        f"nin_labels_{source}.gpkg", driver="GPKG"
    )

# export all
falk.to_file("nin_labels.gpkg", driver="GPKG")

# report
print(falk["class"].value_counts())
