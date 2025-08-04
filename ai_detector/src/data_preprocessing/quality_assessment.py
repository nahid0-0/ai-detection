import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import hashlib
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
import piexif
from collections import defaultdict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageQualityAssessor:
    """Assess quality of collected images for AI detection training."""
    
    def __init__(self, raw_data_path: str):
        self.raw_data_path = Path(raw_data_path)
        self.quality_report = {
            'real_images': {'valid': [], 'invalid': [], 'duplicates': []},
            'ai_images': {'valid': [], 'invalid': [], 'duplicates': []}
        }
        self.image_hashes = {}
        
    def validate_image(self, image_path: Path) -> Dict:
        """Validate if an image is readable and has proper format."""
        try:
            # Try to open with PIL
            with Image.open(image_path) as img:
                # Check if image can be loaded
                img_array = np.array(img)
                
                # Basic validation
                if img_array.size == 0:
                    return {'valid': False, 'error': 'Empty image'}
                
                # Check dimensions
                height, width = img_array.shape[:2]
                if height < 64 or width < 64:
                    return {'valid': False, 'error': f'Image too small: {width}x{height}'}
                
                # Check if image is not completely black or white
                if len(img_array.shape) == 3:
                    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                else:
                    gray = img_array
                
                if np.std(gray) < 5:
                    return {'valid': False, 'error': 'Image has very low contrast'}
                
                # Extract metadata
                metadata = self.extract_metadata(image_path)
                
                return {
                    'valid': True,
                    'width': width,
                    'height': height,
                    'channels': len(img_array.shape),
                    'format': img.format,
                    'mode': img.mode,
                    'metadata': metadata
                }
                
        except Exception as e:
            return {'valid': False, 'error': str(e)}
    
    def extract_metadata(self, image_path: Path) -> Dict:
        """Extract EXIF and other metadata from image."""
        metadata = {}
        
        try:
            # Try to extract EXIF data
            exif_dict = piexif.load(str(image_path))
            if exif_dict:
                metadata['has_exif'] = True
                # Extract basic EXIF info
                if '0th' in exif_dict:
                    metadata['make'] = exif_dict['0th'].get(piexif.ImageIFD.Make, b'').decode('utf-8', errors='ignore')
                    metadata['model'] = exif_dict['0th'].get(piexif.ImageIFD.Model, b'').decode('utf-8', errors='ignore')
                if 'Exif' in exif_dict:
                    metadata['datetime'] = exif_dict['Exif'].get(piexif.ExifIFD.DateTimeOriginal, b'').decode('utf-8', errors='ignore')
            else:
                metadata['has_exif'] = False
        except:
            metadata['has_exif'] = False
        
        # File metadata
        metadata['file_size'] = image_path.stat().st_size
        metadata['file_extension'] = image_path.suffix.lower()
        
        return metadata
    
    def compute_perceptual_hash(self, image_path: Path) -> str:
        """Compute perceptual hash for duplicate detection."""
        try:
            with Image.open(image_path) as img:
                # Resize to 8x8 for simple hash
                img_small = img.resize((8, 8), Image.Resampling.LANCZOS)
                img_gray = img_small.convert('L')
                img_array = np.array(img_gray)
                
                # Compute average
                avg = np.mean(img_array)
                
                # Create hash
                hash_bits = img_array > avg
                hash_string = ''.join(['1' if bit else '0' for bit in hash_bits.flatten()])
                
                return hash_string
        except:
            return None
    
    def detect_duplicates(self, image_list: List[Path]) -> List[List[Path]]:
        """Detect duplicate images using perceptual hashing."""
        hash_groups = defaultdict(list)
        
        for img_path in image_list:
            img_hash = self.compute_perceptual_hash(img_path)
            if img_hash:
                hash_groups[img_hash].append(img_path)
        
        # Return groups with more than one image
        return [group for group in hash_groups.values() if len(group) > 1]
    
    def assess_dataset(self) -> Dict:
        """Assess quality of entire dataset."""
        logger.info("Starting dataset quality assessment...")
        
        for category in ['real_images', 'ai_images']:
            category_path = self.raw_data_path / category
            if not category_path.exists():
                logger.warning(f"Category path {category_path} does not exist")
                continue
            
            logger.info(f"Assessing {category}...")
            image_files = list(category_path.glob('*.jpg')) + list(category_path.glob('*.jpeg')) + list(category_path.glob('*.png'))
            
            valid_images = []
            invalid_images = []
            
            for img_path in image_files:
                if img_path.name.startswith('.'):  # Skip hidden files
                    continue
                    
                validation_result = self.validate_image(img_path)
                if validation_result['valid']:
                    valid_images.append({
                        'path': str(img_path),
                        'info': validation_result
                    })
                else:
                    invalid_images.append({
                        'path': str(img_path),
                        'error': validation_result['error']
                    })
            
            # Detect duplicates among valid images
            valid_paths = [Path(img['path']) for img in valid_images]
            duplicate_groups = self.detect_duplicates(valid_paths)
            
            self.quality_report[category] = {
                'valid': valid_images,
                'invalid': invalid_images,
                'duplicates': duplicate_groups
            }
            
            logger.info(f"{category}: {len(valid_images)} valid, {len(invalid_images)} invalid, {len(duplicate_groups)} duplicate groups")
        
        return self.quality_report
    
    def generate_summary_report(self) -> str:
        """Generate a summary report of the quality assessment."""
        report_lines = ["=== DATASET QUALITY ASSESSMENT REPORT ===\n"]
        
        for category, data in self.quality_report.items():
            report_lines.append(f"\n{category.upper()}:")
            report_lines.append(f"  Valid images: {len(data['valid'])}")
            report_lines.append(f"  Invalid images: {len(data['invalid'])}")
            report_lines.append(f"  Duplicate groups: {len(data['duplicates'])}")
            
            if data['valid']:
                # Calculate average dimensions
                widths = [img['info']['width'] for img in data['valid']]
                heights = [img['info']['height'] for img in data['valid']]
                report_lines.append(f"  Average dimensions: {np.mean(widths):.0f}x{np.mean(heights):.0f}")
                report_lines.append(f"  Size range: {min(widths)}x{min(heights)} to {max(widths)}x{max(heights)}")
            
            if data['invalid']:
                report_lines.append("  Common errors:")
                error_counts = defaultdict(int)
                for img in data['invalid']:
                    error_counts[img['error']] += 1
                for error, count in sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
                    report_lines.append(f"    {error}: {count} images")
        
        return '\n'.join(report_lines)
    
    def save_report(self, output_path: str):
        """Save quality assessment report to file."""
        report = self.generate_summary_report()
        
        with open(output_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Quality report saved to {output_path}")

def main():
    """Main function to run quality assessment."""
    # Paths
    raw_data_path = "data/raw"
    output_path = "data/processed/quality_report.txt"
    
    # Create output directory
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Run assessment
    assessor = ImageQualityAssessor(raw_data_path)
    report = assessor.assess_dataset()
    
    # Save report
    assessor.save_report(output_path)
    
    # Print summary
    print(assessor.generate_summary_report())

if __name__ == "__main__":
    main() 