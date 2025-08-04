#!/usr/bin/env python3
"""
Simple test script to verify Python execution
"""

import sys
import os
from pathlib import Path

def main():
    """Main test function."""
    print("=" * 50)
    print("Python Test Script - AI Detection System")
    print("=" * 50)
    
    # Test basic Python functionality
    print(f"Python version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    print(f"Current working directory: {os.getcwd()}")
    
    # Test imports
    try:
        import numpy as np
        print(f"✓ NumPy version: {np.__version__}")
    except ImportError:
        print("✗ NumPy not available")
    
    try:
        import pandas as pd
        print(f"✓ Pandas version: {pd.__version__}")
    except ImportError:
        print("✗ Pandas not available")
    
    try:
        import yaml
        print("✓ PyYAML available")
    except ImportError:
        print("✗ PyYAML not available")
    
    # Test file operations
    try:
        config_path = Path("config/config.yaml")
        if config_path.exists():
            print("✓ Configuration file found")
        else:
            print("✗ Configuration file not found")
    except Exception as e:
        print(f"✗ Error checking config file: {e}")
    
    # Test directory structure
    directories = [
        "data", "models", "features", "src", "evaluation", 
        "deployment", "config", "tests", "notebooks", "docs", "scripts"
    ]
    
    print("\nDirectory structure check:")
    for dir_name in directories:
        dir_path = Path(dir_name)
        if dir_path.exists():
            print(f"✓ {dir_name}/")
        else:
            print(f"✗ {dir_name}/ (missing)")
    
    print("\n" + "=" * 50)
    print("Test completed successfully!")
    print("=" * 50)

if __name__ == "__main__":
    main() 