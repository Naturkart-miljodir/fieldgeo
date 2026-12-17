
import pandas as pd
from typing import Dict, Tuple

def load_class_mapping_from_csv(csv_path: str) -> Tuple[Dict[int, str], Dict[str, str]]:
    """
    Load class mapping from a CSV file.
    
    Expected columns: class_id, nin_kode, nin_hovedtyper
    
    Returns:
        tuple: (
            id_to_name_mapping: Dict[int, str] (class_id -> nin_hovedtyper),
            code_to_name_mapping: Dict[str, str] (nin_kode -> nin_hovedtyper)
        )
    """
    df = pd.read_csv(csv_path)
    
    # Strip whitespace just in case
    df["nin_hovedtyper"] = df["nin_hovedtyper"].str.strip()
    df["nin_kode"] = df["nin_kode"].str.strip()
    
    # Create mappings
    id_to_name = dict(zip(df["class_id"], df["nin_hovedtyper"]))
    code_to_name = dict(zip(df["nin_kode"], df["nin_hovedtyper"]))
    
    return id_to_name, code_to_name
