"""NiN hovedtype mapping pipeline: NiN training labels, model inference and postprocessing."""

import os

# A system-wide PROJ_LIB/GDAL_DATA pointing at another PROJ database breaks the GDAL bundled with rasterio >= 1.5
# (CRSs silently degrade to local systems); drop them before rasterio is imported so it uses its own data.
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_var, None)

__version__ = "0.1.0"
