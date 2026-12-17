"""Model inference: rerun the delivered NiN models (decoder heads) on input rasters of an area.

1024 px windows every 768 px, every head on every combination of input variants, softmax averaged over the
members, cosine blending of the overlaps. The frozen DINOv3 encoders are not run here: their features are read
from embedding rasters made by scripts/embeddings/make_dino_embeddings.py.
"""

from naturkart.inference.predict import run_predict

__all__ = ["run_predict"]
