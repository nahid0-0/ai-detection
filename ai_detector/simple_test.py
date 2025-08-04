#!/usr/bin/env python3
"""
Simple test script without external dependencies
"""

import sys
import os
from pathlib import Path

def test_basic_functionality():
    """Test basic Python functionality."""
    print("Testing basic Python functionality...")
    
    # Test basic operations
    assert 2 + 2 == 4, "Basic arithmetic failed"
    assert "hello" + " world" == "hello world", "String concatenation failed"
    
    # Test list operations
    test_list = [1, 2, 3, 4, 5]
    assert len(test_list) == 5, "List length failed"
    assert sum(test_list) == 15, "List sum failed"
    
    # Test dictionary operations
    test_dict = {"a": 1, "b": 2, "c": 3}
    assert test_dict["a"] == 1, "Dictionary access failed"
    assert len(test_dict) == 3, "Dictionary length failed"
    
    print("✓ Basic functionality tests passed")

def test_file_operations():
    """Test file and directory operations."""
    print("Testing file operations...")
    
    # Test current directory
    current_dir = os.getcwd()
    assert os.path.exists(current_dir), "Current directory doesn't exist"
    
    # Test path operations
    test_path = Path("test_file.txt")
    
    # Create a test file
    with open(test_path, "w") as f:
        f.write("Hello, World!")
    
    # Check if file exists
    assert test_path.exists(), "Test file creation failed"
    
    # Read the file
    with open(test_path, "r") as f:
        content = f.read()
    assert content == "Hello, World!", "File reading failed"
    
    # Clean up
    test_path.unlink()
    assert not test_path.exists(), "File deletion failed"
    
    print("✓ File operations tests passed")

def test_directory_structure():
    """Test that the project directory structure exists."""
    print("Testing directory structure...")
    
    expected_dirs = [
        "data", "models", "features", "src", "evaluation", 
        "deployment", "config", "tests", "notebooks", "docs", "scripts"
    ]
    
    for dir_name in expected_dirs:
        dir_path = Path(dir_name)
        if dir_path.exists():
            print(f"✓ {dir_name}/ exists")
        else:
            print(f"✗ {dir_name}/ missing")
    
    print("✓ Directory structure check completed")

def test_imports():
    """Test that we can import standard library modules."""
    print("Testing standard library imports...")
    
    # Test standard library imports
    try:
        import json
        print("✓ json module imported")
    except ImportError:
        print("✗ json module failed")
    
    try:
        import datetime
        print("✓ datetime module imported")
    except ImportError:
        print("✗ datetime module failed")
    
    try:
        import math
        print("✓ math module imported")
    except ImportError:
        print("✗ math module failed")
    
    try:
        import random
        print("✓ random module imported")
    except ImportError:
        print("✗ random module failed")
    
    print("✓ Standard library import tests completed")

def main():
    """Main test function."""
    print("=" * 60)
    print("AI Detection System - Python Environment Test")
    print("=" * 60)
    
    print(f"Python version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    print(f"Current working directory: {os.getcwd()}")
    print()
    
    try:
        test_basic_functionality()
        print()
        test_file_operations()
        print()
        test_directory_structure()
        print()
        test_imports()
        print()
        
        print("=" * 60)
        print("🎉 All tests passed! Python environment is working correctly.")
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 