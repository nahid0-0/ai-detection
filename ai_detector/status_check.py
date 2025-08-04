#!/usr/bin/env python3
"""
Comprehensive status check for AI Detection System
"""

import os
import sys
from pathlib import Path
import json

def check_python_environment():
    """Check Python environment."""
    print("🐍 Python Environment Check")
    print("-" * 40)
    
    print(f"Python version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    print(f"Current working directory: {os.getcwd()}")
    print()

def check_directory_structure():
    """Check that all required directories exist."""
    print("📁 Directory Structure Check")
    print("-" * 40)
    
    required_dirs = [
        "data/raw", "data/processed", "data/datasets",
        "models/pretrained", "models/trained", "models/checkpoints",
        "features/deep_learning", "features/forensic", "features/fusion",
        "src/data_preprocessing", "src/feature_extraction", "src/model_training",
        "src/evaluation", "src/deployment",
        "evaluation", "deployment", "config", "tests/unit", "tests/integration",
        "notebooks", "docs/technical", "docs/api", "docs/user_guide",
        "scripts", "logs"
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"✓ {dir_path}/")
        else:
            print(f"✗ {dir_path}/ (missing)")
            all_exist = False
    
    print()
    return all_exist

def check_essential_files():
    """Check that essential files exist."""
    print("📄 Essential Files Check")
    print("-" * 40)
    
    essential_files = [
        "requirements.txt",
        "config/config.yaml",
        "README.md",
        "setup.py",
        ".gitignore",
        "src/__init__.py",
        "src/data_preprocessing/__init__.py",
        "src/data_preprocessing/preprocess.py",
        "scripts/collect_real_images.py",
        "scripts/collect_ai_images.py",
        "tests/unit/test_preprocessing.py",
        "docs/technical/architecture.md"
    ]
    
    all_exist = True
    for file_path in essential_files:
        path = Path(file_path)
        if path.exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} (missing)")
            all_exist = False
    
    print()
    return all_exist

def check_script_executability():
    """Check that scripts are executable."""
    print("🔧 Script Executability Check")
    print("-" * 40)
    
    scripts = [
        "scripts/collect_real_images.py",
        "scripts/collect_ai_images.py",
        "scripts/test_collection.py"
    ]
    
    all_executable = True
    for script_path in scripts:
        path = Path(script_path)
        if path.exists():
            if os.access(path, os.X_OK):
                print(f"✓ {script_path} (executable)")
            else:
                print(f"⚠ {script_path} (not executable)")
                all_executable = False
        else:
            print(f"✗ {script_path} (missing)")
            all_executable = False
    
    print()
    return all_executable

def check_configuration():
    """Check configuration file."""
    print("⚙️ Configuration Check")
    print("-" * 40)
    
    config_path = Path("config/config.yaml")
    if config_path.exists():
        try:
            with open(config_path, 'r') as f:
                content = f.read()
            
            # Check for key configuration sections
            sections = ["data:", "model:", "features:", "training:", "evaluation:", "deployment:"]
            found_sections = []
            
            for section in sections:
                if section in content:
                    found_sections.append(section)
                    print(f"✓ {section}")
                else:
                    print(f"✗ {section} (missing)")
            
            print(f"Configuration file size: {len(content)} characters")
            
        except Exception as e:
            print(f"✗ Error reading config file: {e}")
            return False
    else:
        print("✗ Configuration file not found")
        return False
    
    print()
    return len(found_sections) >= 4  # At least 4 sections should be present

def check_requirements():
    """Check requirements file."""
    print("📦 Requirements Check")
    print("-" * 40)
    
    req_path = Path("requirements.txt")
    if req_path.exists():
        try:
            with open(req_path, 'r') as f:
                lines = f.readlines()
            
            # Count packages
            packages = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
            print(f"✓ Requirements file found with {len(packages)} packages")
            
            # Check for key packages
            key_packages = ["torch", "tensorflow", "opencv", "scikit-learn", "pandas", "numpy"]
            for pkg in key_packages:
                if any(pkg in line for line in packages):
                    print(f"✓ {pkg}")
                else:
                    print(f"⚠ {pkg} (not found)")
            
        except Exception as e:
            print(f"✗ Error reading requirements file: {e}")
            return False
    else:
        print("✗ Requirements file not found")
        return False
    
    print()
    return True

def generate_summary():
    """Generate a summary of the system status."""
    print("📊 System Status Summary")
    print("=" * 50)
    
    checks = [
        ("Directory Structure", check_directory_structure()),
        ("Essential Files", check_essential_files()),
        ("Script Executability", check_script_executability()),
        ("Configuration", check_configuration()),
        ("Requirements", check_requirements())
    ]
    
    passed = sum(1 for _, result in checks if result)
    total = len(checks)
    
    print(f"Passed: {passed}/{total} checks")
    
    if passed == total:
        print("🎉 All checks passed! System is ready for development.")
        print()
        print("Next steps:")
        print("1. Install dependencies: pip3 install -r requirements.txt")
        print("2. Set up virtual environment: python3 -m venv venv")
        print("3. Activate environment: source venv/bin/activate")
        print("4. Run data collection: python3 scripts/collect_real_images.py")
        print("5. Run preprocessing: python3 src/data_preprocessing/preprocess.py")
    else:
        print("⚠️ Some checks failed. Please review the issues above.")
    
    print()

def main():
    """Main function."""
    print("=" * 60)
    print("AI Detection System - Comprehensive Status Check")
    print("=" * 60)
    print()
    
    check_python_environment()
    generate_summary()

if __name__ == "__main__":
    main() 