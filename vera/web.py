#!/usr/bin/env python
"""
VERA Web: Web interface launcher.

Usage:
    python -m vera web
"""

import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def check_dependencies():
    """Check if web dependencies are installed."""
    try:
        import fastapi
        import uvicorn
        return True
    except ImportError:
        return False


def main():
    """Launch the VERA web interface."""
    logger.info("=" * 70)
    logger.info("VERA: Verification Engine for Reproducible Analysis")
    logger.info("=" * 70)
    logger.info("")
    
    if not check_dependencies():
        logger.error("Web dependencies not installed!")
        logger.info("")
        logger.info("Please install them with:")
        logger.info("  pip install -r requirements-web.txt")
        logger.info("")
        return 1
    
    # Check if frontend exists
    frontend_dir = Path(__file__).parent.parent / "frontend"
    if not frontend_dir.exists():
        logger.warning("Frontend not yet set up.")
        logger.info("   The API will be available at http://localhost:8000/docs")
        logger.info("")
    else:
        logger.info("Frontend: http://localhost:5173 (run 'cd frontend && npm run dev')")
    
    logger.info("Backend API: http://localhost:8000")
    logger.info("API Docs: http://localhost:8000/docs")
    logger.info("")
    logger.info("Press Ctrl+C to stop the server")
    logger.info("=" * 70)
    logger.info("")
    
    try:
        import uvicorn
        uvicorn.run(
            "backend.main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
    except KeyboardInterrupt:
        logger.info("\n\nServer stopped.")
        return 0
    except Exception as e:
        logger.error(f"\nError starting server: {e}")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())

