import numpy as np
import pandas as pd
import geopandas as gpd

from .mappings import DEFAULT_CLASS_MAPPING


def model_predict(model, features_df: pd.DataFrame, mapping: dict = None) -> pd.DataFrame:
    """
    Predict classes and confidence scores using a trained model.

    Args:
        model: Trained model with predict_proba method
        features_df: DataFrame containing features with a 'segment_id' column
        mode: Prediction mode. Either "argmax" (returns pred and confidence columns)
              or "prob" (returns full probability distribution for each class)
        mapping: Optional class mapping dictionary {class_id: class_name}.
                 If None, uses DEFAULT_CLASS_MAPPING.

    Returns:
        DataFrame with added prediction columns:
        - mode="argmax": adds 'pred' and 'confidence' columns
        - mode="prob": adds columns named after each class (e.g., 'NA-F', 'NA-IA01', etc.)
    """
    if mapping is None:
        mapping = DEFAULT_CLASS_MAPPING

    feature_cols = [col for col in features_df.columns if col not in ["segment_id"]]
    X = features_df[feature_cols].values
    y_prob = model.predict_proba(X)

    features_df["pred_argmax"] = np.argmax(y_prob, axis=1) + 1
    features_df["pred_prob"] = np.max(y_prob, axis=1)
    # Add probability columns for each class using class names from mapping
    for class_idx in range(y_prob.shape[1]):
        class_id = class_idx + 1
        class_name = mapping.get(class_id, f"class_{class_id}")
        features_df[f"pred_{class_name}"] = y_prob[:, class_idx]

    return features_df
