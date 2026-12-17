import click
import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger
from pathlib import Path

# NiN3 classification dictionaries
hovedtyper_NiN3 = {
        "TA01" : "Nakent berg", 
        "TA03" : "Arktisk-alpin hei og leside", 
        "TA04" : "Arktisk-alpin grasmark",
        "TC01" : "Strandberg",
        "TC02" : "Grotte og overheng",
        "TC03" : "Løsmasse-strand",
        "TC05" : "Strandeng",
        "TC06" : "Fuglefjell-eng",
        "TC07" : "Fugletopp",
        "TC08" : "Snøleie",
        "TD01" : "Rasmark",
        "TD02" : "Flomskredmark",
        "TD03" : "Rasmarkeng",
        "TD04" : "Fosse-eng",
        "TD05" : "Naturlig beitebetinget eng",
        "TD06" : "Rabbe",
        "TE01" : "Sanddynemark",
        "TE02" : "Aktiv skredmark",
        "TE03" : "Åpen flomfastmark",
        "TE05" : "Oppfrysingsmark",
        "TE06" : "Marin driftvoll",
        "TE08" : "Flommarkseng",
        "TE09" : "Isinnfrysingsmark",
        "TG01" : "Nakne løsmasser",
        "TK01" : "Semi-naturlig eng",
        "TX01" : "Tresatt areal",
        "TX02" : "Åpent areal under tregrensa",
        "TX03" : "Sterkt påvirket areal",
        "VA01" : "Åpen jordvannsmyr",
        "VC01" : "Åpen nedbørsmyr",
        "VC02" : "Torvmarkskilde",
        "VC03" : "Grunnkilde",
        "VC04" : "Våt- og kildesnøleie",
        "VC05" : "Permafrost-våtmark",
        "VE01" : "Oppfrysingsvåtmark",
        "VK01" : "Slåttemyr",
        "VK02" : "Semi-naturlig våteng",
        "VX01" : "Sterkt påvirket areal på våtmark",
        "I" : "Snø- og issystemer",
        "L" : "Limniske systemer"
        }

hovedtypegrupper_NiN3 = {
    "NA-I" : "Snø- og issystemer",
    "NA-M" : "Marine  bunnsystemer",
    "NA-S" : "Marine  vannmassesystemer",
    "NA-T" : "Fastmarkssystemer",
    "NA-V" : "Våtmarkssystemer",
    "NA-F" : "Limnisje vannmassesystemer",
    "NA-L" : "Innsjøbunnsystemer",
    "NA-O" : "Elvebunnsystemer"}

def split_column(column):
    """Split h_type into code and name components."""
    if column:
        if "_" in column:
            parts = column.split("_", 1)  # Split into two parts at the first underscore
            return parts[0], parts[1]    # Return both parts
        else:
            return column, None  # No underscore, assign the whole string to the first part
    else:
        return None, None

@click.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.argument("output_file", type=click.Path())
@click.option(
    "--epsg-id",
    type=int,
    required=False,
    help="EPSG code for the coordinate reference system",
)
@click.option(
    "--kilde",
    type=str,
    default="Sallir",
    help="Source of the labels (default: Sallir)",
)
def format_labels(input_file, output_file, epsg_id, kilde):
    """Process NiN (Nature in Norway) data and standardize the output format."""
    input_file = Path(input_file)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Converting and merging data for {input_file.stem}")
    
    # Read input file
    gdf = gpd.read_file(input_file)
    
    # Process hovedtype and hovedtypegruppe
    gdf["hovedtype_kode"] = gdf["H_type"].str.split("-", expand=False).str[1]
    gdf["hovedtypegruppe_kode"] = gdf["H_type"].str[:4]
    
    # Map codes to names
    gdf["hovedtypegruppe_navn"] = (
        gdf["hovedtypegruppe_kode"]
        .map(hovedtypegrupper_NiN3)
        .fillna(np.nan)
        .replace([np.nan], [None])
    )
    gdf["hovedtype_navn"] = (
        gdf["hovedtype_kode"]
        .map(hovedtyper_NiN3)
        .fillna(np.nan)
        .replace([np.nan], [None])
    )
    
    # Process kartleggingsenhet and subtypes
    gdf["kartleggingsenhet"] = gdf["KE_type"]
    gdf[["subtype_kode", "subtype_navn"]] = (
        gdf["kartleggingsenhet"].apply(split_column).apply(pd.Series)
    )
    
    # Add kilde column
    gdf["kilde"] = kilde
    
    # Reorder and rename columns
    new_order = [
        "id", "hovedtypegruppe_kode", "hovedtypegruppe_navn", 
        "hovedtype_kode", "hovedtype_navn", "kartleggingsenhet",
        "subtype_kode", "subtype_navn", "UF", "KI", "SV",
        "Kommentar", "Usikkerhet", "Kartlegger", "kilde", "Dato", "geometry"
    ]
    
    gdf_new = gdf[new_order]
    
    # Rename columns to lowercase
    gdf_new = gdf_new.rename(columns={
        "UF": "uf",
        "KI": "ki",
        "SV": "sv",
        "Kommentar": "kommentar",
        "Usikkerhet": "usikkerhet",
        "Kartlegger": "kartlegger",
        "Dato": "dato",
    })
    
    # Clean up geometries
    logger.info(f"Removed {gdf_new[~gdf_new.is_valid].shape[0]} invalid geometries")
    gdf_new = gdf_new[gdf_new.is_valid]
    
    # Remove duplicates
    logger.info(f"Dropped {gdf_new.shape[0] - gdf_new.drop_duplicates().shape[0]} duplicate geometries")
    gdf_new = gdf_new.drop_duplicates()
    
    # Reset indices and IDs
    gdf_new["id"] = np.arange(gdf_new.shape[0])
    gdf_new.index = np.arange(gdf_new.shape[0])
    
    # Set CRS and save
    if epsg_id:
        logger.info("No EPSG id provided, using original CRS")
        gdf_new = gdf_new.set_crs(epsg=epsg_id, allow_override=True)
    gdf_new.to_file(output_file)
    logger.info(f"File saved at {output_file}")

if __name__ == "__main__":
    format_labels()