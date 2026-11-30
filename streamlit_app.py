#!/usr/bin/env python3
"""
Streamlit Cloud Entry Point for RegimeSwing Dashboard.
This file is the main entry point for Streamlit Cloud deployment.
"""
import sys
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).parent.absolute()
sys.path.insert(0, str(ROOT_DIR))

# Import and run the dashboard
from dashboard.app import main

if __name__ == "__main__":
    main()