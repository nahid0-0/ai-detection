#!/usr/bin/env python3
"""
Working Pipeline Execution Script

This script runs preprocessing and feature extraction on your AI detection dataset
using direct implementations to avoid import issues.
"""

import sys
import time
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any
import json
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def setup_directories():
    """Create necessary directories for pipeline execution."""
    directories = [
        "data/processed/ai_images",
        "data/processed/real_images", 
        "data/splits/train/ai_images",
        "data/splits/train/real_images",
        "data/splits/val/ai_images", 
        "data/splits/val/real_images",
        "data/splits/test/ai_images",
        "data/splits/test/real_images",
        "data/features",
        "data/reports"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Created {len(directories)} directories")

def validate_and_preprocess_images():
    """Validate and preprocess all images."""
    from PIL import Image
    import numpy as np
    
    print("\n🔍 Step 1: Image Validation and Preprocessing")
    print("-" * 50)
    
    raw_data_path = Path("data/raw")
    processed_data_path = Path("data/processed")
    
    # Process AI images
    ai_images = list((raw_data_path / "ai_images").glob("*.jpg"))
    real_images = list((raw_data_path / "real_images").glob("*.jpg"))
    
    print(f"Found {len(ai_images)} AI images and {len(real_images)} real images")
    
    results = {
        "ai_images": {"processed": 0, "failed": 0, "total": len(ai_images)},
        "real_images": {"processed": 0, "failed": 0, "total": len(real_images)}
    }
    
    # Process AI images
    print("Processing AI images...")
    for img_path in ai_images:
        try:
            with Image.open(img_path) as img:
                # Validate dimensions
                if img.width < 32 or img.height < 32:
                    results["ai_images"]["failed"] += 1
                    continue
                
                # Resize to standard size
                processed_img = img.resize((512, 512), Image.Resampling.LANCZOS)
                
                # Convert to RGB if needed
                if processed_img.mode != 'RGB':
                    processed_img = processed_img.convert('RGB')
                
                # Save processed image
                output_path = processed_data_path / "ai_images" / img_path.name
                processed_img.save(output_path, "JPEG", quality=95)
                results["ai_images"]["processed"] += 1
                
        except Exception as e:
            logger.error(f"Failed to process AI image {img_path}: {e}")
            results["ai_images"]["failed"] += 1
    
    # Process real images
    print("Processing real images...")
    for img_path in real_images:
        try:
            with Image.open(img_path) as img:
                # Validate dimensions
                if img.width < 32 or img.height < 32:
                    results["real_images"]["failed"] += 1
                    continue
                
                # Resize to standard size
                processed_img = img.resize((512, 512), Image.Resampling.LANCZOS)
                
                # Convert to RGB if needed
                if processed_img.mode != 'RGB':
                    processed_img = processed_img.convert('RGB')
                
                # Save processed image
                output_path = processed_data_path / "real_images" / img_path.name
                processed_img.save(output_path, "JPEG", quality=95)
                results["real_images"]["processed"] += 1
                
        except Exception as e:
            logger.error(f"Failed to process real image {img_path}: {e}")
            results["real_images"]["failed"] += 1
    
    # Print results
    for category, stats in results.items():
        success_rate = (stats["processed"] / stats["total"] * 100) if stats["total"] > 0 else 0
        print(f"✅ {category}: {stats['processed']}/{stats['total']} processed ({success_rate:.1f}% success)")
    
    return results

def split_dataset():
    """Split the processed dataset into train/val/test sets."""
    import random
    
    print("\n📂 Step 2: Dataset Splitting")
    print("-" * 50)
    
    processed_path = Path("data/processed")
    splits_path = Path("data/splits")
    
    # Get processed images
    ai_images = list((processed_path / "ai_images").glob("*.jpg"))
    real_images = list((processed_path / "real_images").glob("*.jpg"))
    
    print(f"Splitting {len(ai_images)} AI images and {len(real_images)} real images")
    
    # Shuffle images
    random.seed(42)
    random.shuffle(ai_images)
    random.shuffle(real_images)
    
    # Split ratios
    train_ratio, val_ratio, test_ratio = 0.7, 0.15, 0.15
    
    results = {}
    
    for category, images in [("ai_images", ai_images), ("real_images", real_images)]:
        total = len(images)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        
        train_images = images[:train_end]
        val_images = images[train_end:val_end]
        test_images = images[val_end:]
        
        # Copy images to split directories
        for split_name, split_images in [("train", train_images), ("val", val_images), ("test", test_images)]:
            split_dir = splits_path / split_name / category
            
            for img_path in split_images:
                output_path = split_dir / img_path.name
                # Copy file
                import shutil
                shutil.copy2(img_path, output_path)
        
        results[category] = {
            "train": len(train_images),
            "val": len(val_images), 
            "test": len(test_images),
            "total": total
        }
        
        print(f"✅ {category}: train={len(train_images)}, val={len(val_images)}, test={len(test_images)}")
    
    return results

def extract_basic_features():
    """Extract basic statistical and texture features from images."""
    from PIL import Image
    import numpy as np
    from scipy import stats
    
    print("\n🧠 Step 3: Feature Extraction")
    print("-" * 50)
    
    splits_path = Path("data/splits")
    features_path = Path("data/features")
    
    all_features = []
    all_labels = []
    all_paths = []
    
    # Process each split
    for split_name in ["train", "val", "test"]:
        print(f"Extracting features from {split_name} set...")
        
        split_dir = splits_path / split_name
        
        # Process AI images (label = 1)
        ai_images = list((split_dir / "ai_images").glob("*.jpg"))
        for img_path in ai_images:
            try:
                features = extract_image_features(img_path)
                if features is not None:
                    all_features.append(features)
                    all_labels.append(1)  # AI generated
                    all_paths.append(str(img_path))
            except Exception as e:
                logger.error(f"Failed to extract features from {img_path}: {e}")
        
        # Process real images (label = 0)
        real_images = list((split_dir / "real_images").glob("*.jpg"))
        for img_path in real_images:
            try:
                features = extract_image_features(img_path)
                if features is not None:
                    all_features.append(features)
                    all_labels.append(0)  # Real
                    all_paths.append(str(img_path))
            except Exception as e:
                logger.error(f"Failed to extract features from {img_path}: {e}")
        
        print(f"   Processed {len(ai_images)} AI images and {len(real_images)} real images")
    
    # Save features
    if all_features:
        features_array = np.array(all_features)
        labels_array = np.array(all_labels)
        
        # Save as compressed numpy arrays
        np.savez_compressed(
            features_path / "extracted_features.npz",
            features=features_array,
            labels=labels_array,
            paths=all_paths,
            feature_names=get_feature_names()
        )
        
        print(f"✅ Extracted features from {len(all_features)} images")
        print(f"   Feature dimensions: {features_array.shape}")
        print(f"   AI images: {np.sum(labels_array)}")
        print(f"   Real images: {len(labels_array) - np.sum(labels_array)}")
        
        return {
            "total_images": len(all_features),
            "feature_dimensions": features_array.shape[1],
            "ai_images": int(np.sum(labels_array)),
            "real_images": int(len(labels_array) - np.sum(labels_array))
        }
    
    return None

def extract_image_features(img_path: Path):
    """Extract comprehensive features from a single image."""
    from PIL import Image
    import numpy as np
    from scipy import stats
    
    with Image.open(img_path) as img:
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Convert to numpy array
        img_array = np.array(img)
        
        features = []
        
        # 1. Color statistics (18 features)
        for channel in range(3):  # RGB channels
            channel_data = img_array[:, :, channel].flatten()
            features.extend([
                np.mean(channel_data),
                np.std(channel_data),
                np.median(channel_data),
                stats.skew(channel_data),
                stats.kurtosis(channel_data),
                np.percentile(channel_data, 25),
                np.percentile(channel_data, 75)
            ])
        
        # 2. Texture features using Local Binary Pattern approximation (8 features)
        gray = np.mean(img_array, axis=2).astype(np.uint8)
        
        # Simple texture measures
        # Horizontal differences
        h_diff = np.diff(gray, axis=1)
        features.extend([
            np.mean(np.abs(h_diff)),
            np.std(h_diff)
        ])
        
        # Vertical differences  
        v_diff = np.diff(gray, axis=0)
        features.extend([
            np.mean(np.abs(v_diff)),
            np.std(v_diff)
        ])
        
        # Diagonal differences
        d1_diff = np.diff(gray, axis=0)[:, :-1] - np.diff(gray, axis=1)[:-1, :]
        features.extend([
            np.mean(np.abs(d1_diff)),
            np.std(d1_diff)
        ])
        
        # Edge density
        edges = np.abs(h_diff).sum() + np.abs(v_diff).sum()
        features.extend([
            edges / (gray.shape[0] * gray.shape[1]),
            np.mean(gray)
        ])
        
        # 3. Frequency domain features (8 features)
        # Simple DCT-like features
        from scipy.fft import fft2, fftshift
        
        # FFT of grayscale image
        f_transform = fft2(gray)
        f_shift = fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        
        # Frequency domain statistics
        features.extend([
            np.mean(magnitude_spectrum),
            np.std(magnitude_spectrum),
            np.sum(magnitude_spectrum[:gray.shape[0]//4, :gray.shape[1]//4]),  # Low freq
            np.sum(magnitude_spectrum[3*gray.shape[0]//4:, 3*gray.shape[1]//4:]),  # High freq
        ])
        
        # 4. Noise estimation (4 features)
        # Estimate noise using Laplacian
        laplacian_kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
        
        noise_estimates = []
        for channel in range(3):
            from scipy.ndimage import convolve
            convolved = convolve(img_array[:, :, channel].astype(float), laplacian_kernel)
            noise_estimates.append(np.std(convolved))
        
        features.extend(noise_estimates)
        features.append(np.mean(noise_estimates))
        
        import numpy as np
        return np.array(features, dtype=np.float32)

def get_feature_names() -> List[str]:
    """Get names for all extracted features."""
    names = []
    
    # Color statistics
    channels = ['R', 'G', 'B']
    stats_names = ['mean', 'std', 'median', 'skew', 'kurtosis', 'q25', 'q75']
    for channel in channels:
        for stat in stats_names:
            names.append(f'color_{channel}_{stat}')
    
    # Texture features
    names.extend([
        'texture_h_diff_mean', 'texture_h_diff_std',
        'texture_v_diff_mean', 'texture_v_diff_std', 
        'texture_d_diff_mean', 'texture_d_diff_std',
        'edge_density', 'gray_mean'
    ])
    
    # Frequency features
    names.extend([
        'freq_magnitude_mean', 'freq_magnitude_std',
        'freq_low_energy', 'freq_high_energy'
    ])
    
    # Noise features
    names.extend(['noise_R', 'noise_G', 'noise_B', 'noise_mean'])
    
    return names

def generate_report(preprocessing_results, splitting_results, feature_results):
    """Generate a comprehensive pipeline report."""
    print("\n📋 Step 4: Report Generation")
    print("-" * 50)
    
    report = {
        "pipeline_execution": {
            "timestamp": datetime.now().isoformat(),
            "status": "completed"
        },
        "preprocessing": preprocessing_results,
        "splitting": splitting_results,
        "feature_extraction": feature_results,
        "summary": {
            "total_images_processed": 0,
            "total_features_extracted": 0,
            "overall_success": True
        }
    }
    
    # Calculate summary statistics
    if preprocessing_results:
        total_processed = sum(stats["processed"] for stats in preprocessing_results.values())
        total_images = sum(stats["total"] for stats in preprocessing_results.values())
        report["summary"]["total_images_processed"] = total_processed
        report["summary"]["preprocessing_success_rate"] = (total_processed / total_images * 100) if total_images > 0 else 0
    
    if feature_results:
        report["summary"]["total_features_extracted"] = feature_results["total_images"]
        report["summary"]["feature_dimensions"] = feature_results["feature_dimensions"]
    
    # Save report
    reports_path = Path("data/reports")
    report_file = reports_path / f"pipeline_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"✅ Report saved to: {report_file}")
    
    # Print summary
    print(f"\n📊 Pipeline Summary:")
    print(f"   Total images processed: {report['summary']['total_images_processed']}")
    if 'preprocessing_success_rate' in report['summary']:
        print(f"   Preprocessing success rate: {report['summary']['preprocessing_success_rate']:.1f}%")
    if feature_results:
        print(f"   Features extracted: {feature_results['total_images']} images")
        print(f"   Feature dimensions: {feature_results['feature_dimensions']}")
        print(f"   AI images: {feature_results['ai_images']}")
        print(f"   Real images: {feature_results['real_images']}")
    
    return report

def main():
    """Execute the complete pipeline."""
    print("🚀 Starting AI Detection Pipeline")
    print("=" * 50)
    
    start_time = time.time()
    
    try:
        # Setup directories
        setup_directories()
        
        # Step 1: Validate and preprocess images
        preprocessing_results = validate_and_preprocess_images()
        
        # Step 2: Split dataset
        splitting_results = split_dataset()
        
        # Step 3: Extract features
        feature_results = extract_basic_features()
        
        # Step 4: Generate report
        report = generate_report(preprocessing_results, splitting_results, feature_results)
        
        # Final summary
        total_time = time.time() - start_time
        print(f"\n✨ Pipeline completed successfully!")
        print(f"⏱️  Total execution time: {total_time/60:.1f} minutes")
        print(f"📁 Results saved in data/ directory")
        print(f"📋 Report: {Path('data/reports').glob('pipeline_report_*.json').__next__()}")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)