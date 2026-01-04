"""
FastAPI backend for Replication Agent web UI.
Serves demo results and provides API for viewing completed replications.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path
import logging

from backend.api import demos

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Replication Agent API",
    description="API for viewing ML benchmark replication results",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174", "http://localhost:3000"],  # Vite default ports
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(demos.router, prefix="/api", tags=["demos"])

# Serve static files (demo figures)
DEMO_DIR = Path(__file__).parent.parent / "demo"
if DEMO_DIR.exists():
    app.mount("/static/demo", StaticFiles(directory=str(DEMO_DIR)), name="demo")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Replication Agent API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

