"""
Data Preprocessing Pipeline for AI Image Detection System

This module implements the data preprocessing pipeline as outlined in the guide,
including data quality assessment, standardization, and dataset splitting.
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageOps
import pandas as pd
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
import shutil
from sklearn.model_selection import train_test_split
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImagePreprocessor:
    """Preprocess images for AI detection training."""
    
    def __init__(self, config: Dict = None):
        self.config = config or {
            'target_size': (512, 512),
            'crop_strategy': 'center',  # 'center', 'resize', 'smart'
            'output_format': 'PNG',
            'quality': 95,
            'normalize': True,
            'augment': False
        }
        
    def load_image(self, image_path: Path) -> Optional[np.ndarray]:
        """Load image and convert to RGB."""
        try:
            with Image.open(image_path) as img:
                # Convert to RGB if needed
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                return np.array(img)
        except Exception as e:
            logger.error(f"Error loading {image_path}: {e}")
            return None
    
    def resize_image(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize image to target size."""
        height, width = target_size
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)
    
    def center_crop(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Center crop image to target size."""
        h, w = image.shape[:2]
        target_h, target_w = target_size
        
        # Calculate crop coordinates
        start_h = max(0, (h - target_h) // 2)
        start_w = max(0, (w - target_w) // 2)
        end_h = min(h, start_h + target_h)
        end_w = min(w, start_w + target_w)
        
        return image[start_h:end_h, start_w:end_w]
    
    def smart_crop(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Smart crop using face detection or saliency."""
        # For now, use center crop as fallback
        # TODO: Implement face detection or saliency-based cropping
        return self.center_crop(image, target_size)
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize image pixel values."""
        if image.dtype == np.uint8:
            return image.astype(np.float32) / 255.0
        return image
    
    def preprocess_single_image(self, image_path: Path, output_path: Path) -> Dict:
        """Preprocess a single image."""
        # Load image
        image = self.load_image(image_path)
        if image is None:
            return {'success': False, 'error': 'Failed to load image'}
        
        # Store original dimensions
        original_h, original_w = image.shape[:2]
        
        # Apply cropping/resizing strategy
        if self.config['crop_strategy'] == 'center':
            image = self.center_crop(image, self.config['target_size'])
        elif self.config['crop_strategy'] == 'smart':
            image = self.smart_crop(image, self.config['target_size'])
        else:  # resize
            image = self.resize_image(image, self.config['target_size'])
        
        # Normalize if requested
        if self.config['normalize']:
            image = self.normalize_image(image)
        
        # Save processed image
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            if self.config['output_format'] == 'PNG':
                # Convert back to uint8 for saving
                if image.dtype == np.float32:
                    image = (image * 255).astype(np.uint8)
                
                with Image.fromarray(image) as img:
                    img.save(output_path, 'PNG', optimize=True)
            else:
                # Save as JPEG
                if image.dtype == np.float32:
                    image = (image * 255).astype(np.uint8)
                
                cv2.imwrite(str(output_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 
                           [cv2.IMWRITE_JPEG_QUALITY, self.config['quality']])
            
            return {
                'success': True,
                'original_size': (original_w, original_h),
                'processed_size': self.config['target_size'],
                'file_size': output_path.stat().st_size
            }
            
        except Exception as e:
            return {'success': False, 'error': f'Failed to save image: {e}'}
    
    def preprocess_dataset(self, raw_data_path: str, output_path: str, 
                          valid_images: Dict) -> Dict:
        """Preprocess entire dataset."""
        raw_path = Path(raw_data_path)
        output_path = Path(output_path)
        
        # Create output directories
        for category in ['real_images', 'ai_images']:
            (output_path / category).mkdir(parents=True, exist_ok=True)
        
        preprocessing_stats = {
            'real_images': {'processed': 0, 'failed': 0, 'errors': []},
            'ai_images': {'processed': 0, 'failed': 0, 'errors': []}
        }
        
        for category in ['real_images', 'ai_images']:
            logger.info(f"Preprocessing {category}...")
            
            for img_info in valid_images[category]['valid']:
                img_path = Path(img_info['path'])
                relative_path = img_path.relative_to(raw_path)
                output_file = output_path / relative_path
                
                # Change extension if needed
                if self.config['output_format'] == 'PNG':
                    output_file = output_file.with_suffix('.png')
                else:
                    output_file = output_file.with_suffix('.jpg')
                
                result = self.preprocess_single_image(img_path, output_file)
                
                if result['success']:
                    preprocessing_stats[category]['processed'] += 1
                else:
                    preprocessing_stats[category]['failed'] += 1
                    preprocessing_stats[category]['errors'].append({
                        'file': str(img_path),
                        'error': result['error']
                    })
        
        return preprocessing_stats
    
    def create_dataset_splits(self, processed_data_path: str, 
                             output_path: str, test_size: float = 0.15,
                             val_size: float = 0.15, random_state: int = 42) -> Dict:
        """Create train/validation/test splits."""
        processed_path = Path(processed_data_path)
        output_path = Path(output_path)
        
        # Create split directories
        for split in ['train', 'val', 'test']:
            for category in ['real_images', 'ai_images']:
                (output_path / split / category).mkdir(parents=True, exist_ok=True)
        
        splits_info = {}
        
        for category in ['real_images', 'ai_images']:
            category_path = processed_path / category
            if not category_path.exists():
                continue
            
            # Get all image files
            image_files = list(category_path.glob('*.jpg')) + list(category_path.glob('*.png'))
            image_files = [f for f in image_files if not f.name.startswith('.')]
            
            if not image_files:
                continue
            
            # Create splits
            train_files, temp_files = train_test_split(
                image_files, test_size=test_size + val_size, 
                random_state=random_state, shuffle=True
            )
            
            val_size_adjusted = val_size / (test_size + val_size)
            val_files, test_files = train_test_split(
                temp_files, test_size=1 - val_size_adjusted,
                random_state=random_state, shuffle=True
            )
            
            # Copy files to appropriate directories
            splits = {
                'train': train_files,
                'val': val_files,
                'test': test_files
            }
            
            category_stats = {}
            for split_name, files in splits.items():
                split_dir = output_path / split_name / category
                
                for file_path in files:
                    dest_path = split_dir / file_path.name
                    shutil.copy2(file_path, dest_path)
                
                category_stats[split_name] = len(files)
            
            splits_info[category] = category_stats
            
            logger.info(f"{category}: train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")
        
        return splits_info
    
    def create_dataset_metadata(self, dataset_path: str, output_path: str) -> Dict:
        """Create metadata file for the dataset."""
        dataset_path = Path(dataset_path)
        metadata = {
            'dataset_info': {
                'name': 'AI_Detection_Dataset',
                'version': '1.0',
                'description': 'Dataset for AI-generated image detection',
                'created_date': pd.Timestamp.now().isoformat()
            },
            'splits': {},
            'statistics': {}
        }
        
        for split in ['train', 'val', 'test']:
            split_path = dataset_path / split
            if not split_path.exists():
                continue
            
            split_info = {}
            for category in ['real_images', 'ai_images']:
                category_path = split_path / category
                if category_path.exists():
                    files = list(category_path.glob('*.jpg')) + list(category_path.glob('*.png'))
                    files = [f for f in files if not f.name.startswith('.')]
                    split_info[category] = len(files)
            
            metadata['splits'][split] = split_info
        
        # Calculate overall statistics
        total_images = 0
        for split_info in metadata['splits'].values():
            for count in split_info.values():
                total_images += count
        
        metadata['statistics'] = {
            'total_images': total_images,
            'preprocessing_config': self.config
        }
        
        # Save metadata
        metadata_path = Path(output_path) / 'dataset_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Dataset metadata saved to {metadata_path}")
        return metadata

def main():
    """Main function to run preprocessing pipeline."""
    # Configuration
    config = {
        'target_size': (512, 512),
        'crop_strategy': 'center',
        'output_format': 'PNG',
        'quality': 95,
        'normalize': False,  # Keep as uint8 for storage
        'augment': False
    }
    
    # Paths
    raw_data_path = "data/raw"
    processed_data_path = "data/processed/images"
    dataset_path = "data/datasets"
    
    # Create directories
    os.makedirs(processed_data_path, exist_ok=True)
    os.makedirs(dataset_path, exist_ok=True)
    
    # Initialize preprocessor
    preprocessor = ImagePreprocessor(config)
    
    # Load quality assessment results (assuming it exists)
    quality_report_path = "data/processed/quality_report.txt"
    if not os.path.exists(quality_report_path):
        logger.error("Quality assessment report not found. Run quality_assessment.py first.")
        return
    
    # For now, we'll process all images in raw directory
    # In a real scenario, you'd load the quality assessment results
    logger.info("Starting preprocessing...")
    
    # Process images (simplified version - process all images)
    raw_path = Path(raw_data_path)
    valid_images = {
        'real_images': {'valid': []},
        'ai_images': {'valid': []}
    }
    
    # Collect valid images
    for category in ['real_images', 'ai_images']:
        category_path = raw_path / category
        if category_path.exists():
            image_files = list(category_path.glob('*.jpg')) + list(category_path.glob('*.png'))
            for img_path in image_files:
                if not img_path.name.startswith('.'):
                    valid_images[category]['valid'].append({'path': str(img_path)})
    
    # Preprocess dataset
    stats = preprocessor.preprocess_dataset(raw_data_path, processed_data_path, valid_images)
    
    # Create dataset splits
    splits_info = preprocessor.create_dataset_splits(processed_data_path, dataset_path)
    
    # Create metadata
    metadata = preprocessor.create_dataset_metadata(dataset_path, dataset_path)
    
    # Print summary
    print("\n=== PREPROCESSING SUMMARY ===")
    for category, stat in stats.items():
        print(f"\n{category}:")
        print(f"  Processed: {stat['processed']}")
        print(f"  Failed: {stat['failed']}")
    
    print(f"\nDataset splits created in: {dataset_path}")
    print(f"Total images: {metadata['statistics']['total_images']}")

if __name__ == "__main__":
    main() 