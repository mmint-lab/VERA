#!/usr/bin/env python
"""
VERA: Verification Engine for Reproducible Analysis

Entry point for running VERA as a module:
    python -m vera --pdf path/to/paper.pdf     # Replicate a paper
    python -m vera web                          # Start web interface
"""

import sys

def main():
    """Main entry point for VERA."""
    if len(sys.argv) > 1 and sys.argv[1] == "web":
        # Start web interface
        from .web import main as web_main
        sys.exit(web_main())
    else:
        # Run CLI replication
        from .cli import main as cli_main
        sys.exit(cli_main(sys.argv[1:]))


if __name__ == "__main__":
    main()

