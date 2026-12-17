#!/usr/bin/env -S uv run
# /// script
# dependencies = [
#   "fastapi",
#   "uvicorn",
#   "python-dotenv",
# ]
# ///
"""
Minimal static file server for GeoTIFF with HTTP Basic Authentication.
Run: uv run serve.py
"""

from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.responses import FileResponse
from dotenv import load_dotenv
import os
import secrets
import uvicorn


# Load environment variables from .env file
load_dotenv()
app = FastAPI()
security = HTTPBasic()

# Settings
USERNAME = os.getenv("RASTER_USERNAME")
PASSWORD = os.getenv("RASTER_PASSWORD")
PORT = 8000
WORKERS = 4
RASTER_DIR = "/mnt/s/Services/raster_server/fjell"

# Configure credentials from environment variables
if not USERNAME or not PASSWORD:
    raise ValueError(
        "RASTER_USERNAME and RASTER_PASSWORD must be set in environment variables or .env file"
    )


def verify_credentials(credentials: HTTPBasicCredentials = Depends(security)):
    """Verify HTTP Basic Auth credentials"""
    correct_username = secrets.compare_digest(credentials.username, USERNAME)
    correct_password = secrets.compare_digest(credentials.password, PASSWORD)
    if not (correct_username and correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/rasters/{file_path:path}")
async def serve_raster(file_path: str, username: str = Depends(verify_credentials)):
    """Serve raster files with authentication"""
    full_path = os.path.join(RASTER_DIR, file_path)
    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(full_path)


if __name__ == "__main__":
    uvicorn.run("serve:app", host="0.0.0.0", port=PORT, workers=WORKERS)
