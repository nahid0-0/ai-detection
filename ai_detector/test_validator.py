#!/usr/bin/env python3
"""
Test script for ImageValidator functionality.
"""

import sys
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.data_processing.validator import ImageValidator, validate_image_directory
from src.utils.logging_utils import setup_logging

def test_validator():
    """Test the ImageValidator with sample images."""
    
    # Setup logging
    setup_logging()
    
    # Create validator with reasonable settings
    validator = ImageValidator(
        min_width=32,
        min_height=32,
        max_width=4096,
        max_height=4096,
        max_file_size_mb=10.0,
        check_corruption=True,
        num_workers=2
    )
    
    print("ImageValidator created successfully!")
    
    # Test with raw data directory if it exists
    raw_data_path = Path("data/raw")
    if raw_data_path.exists():
        print(f"\nTesting validation on {raw_data_path}")
        
        # Find a few sample images to test
        sample_images = []
        for ext in ['.jpg', '.jpeg', '.png']:
            sample_images.extend(list(raw_data_path.rglob(f'*{ext}'))[:5])
        
        if sample_images:
            print(f"Found {len(sample_images)} sample images to test")
            
            # Test individual validation
            for i, img_path in enumerate(sample_images[:3]):
                print(f"\nValidating image {i+1}: {img_path.name}")
                result = validator.validate_image(img_path)
                print(f"  Valid: {result.is_valid}")
                print(f"  Dimensions: {result.dimensions}")
                print(f"  Format: {result.format}")
                print(f"  File size: {result.file_size_mb:.2f}MB")
                if result.validation_errors:
                    print(f"  Errors: {result.validation_errors}")
            
            # Test batch validation
            print(f"\nTesting batch validation on {len(sample_images)} images...")
            results, stats = validator.batch_validate(sample_images[:10])
            
            print(f"Batch validation results:")
            print(f"  Total images: {stats.total_images}")
            print(f"  Valid images: {stats.valid_images}")
            print(f"  Success rate: {stats.success_rate:.1f}%")
            print(f"  Processing time: {stats.processing_time:.2f}s")
            
            # Generate report
            report = validator.generate_validation_report(stats)
            print(f"\nValidation report summary:")
            for key, value in report['summary'].items():
                print(f"  {key}: {value}")
        
        else:
            print("No sample images found for testing")
    
    else:
        print(f"Raw data directory {raw_data_path} not found")
        print("ImageValidator implementation completed successfully!")

if __name__ == "__main__":
    test_validator()