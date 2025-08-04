#!/usr/bin/env python3
"""
Simplified Forensic Feature Extraction for AI Detection

This script extracts essential forensic features that are effective
for detecting AI-generated images, with simplified implementations
to avoid import issues.
"""

import sys
import time
import logging
from pathlib import Path
from typing import List
import numpy as np
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def extract_forensic_features(img_path: Path) -> np.ndarray:
    """Extract simplified forensic features from a single image."""
    from PIL import Image
    import numpy as np
    
    with Image.open(img_path) as img:
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Convert to numpy array
        img_array = np.array(img, dtype=np.float32)
        gray = np.mean(img_array, axis=2)
        
        features = []
        
        # 1. Color Distribution Features (12 features)
        for channel in range(3):  # RGB channels
            channel_data = img_array[:, :, channel]
            
            # Basic statistics
            features.extend([
                np.mean(channel_data),
                np.std(channel_data),
                np.median(channel_data),
                np.percentile(channel_data, 25)
            ])
        
        # 2. Texture and Edge Features (16 features)
        # Horizontal gradients
        h_grad = np.abs(np.diff(gray, axis=1))
        features.extend([
            np.mean(h_grad),
            np.std(h_grad),
            np.max(h_grad),
            np.percentile(h_grad, 95)
        ])
        
        # Vertical gradients
        v_grad = np.abs(np.diff(gray, axis=0))
        features.extend([
            np.mean(v_grad),
            np.std(v_grad),
            np.max(v_grad),
            np.percentile(v_grad, 95)
        ])
        
        # Diagonal gradients (simplified)
        d_grad = np.abs(gray[1:, 1:] - gray[:-1, :-1])
        features.extend([
            np.mean(d_grad),
            np.std(d_grad),
            np.max(d_grad),
            np.percentile(d_grad, 95)
        ])
        
        # Local variance (texture measure)
        kernel_size = 5
        h, w = gray.shape
        local_vars = []
        for i in range(0, h - kernel_size, kernel_size):
            for j in range(0, w - kernel_size, kernel_size):
                patch = gray[i:i+kernel_size, j:j+kernel_size]
                local_vars.append(np.var(patch))
        
        if local_vars:
            features.extend([
                np.mean(local_vars),
                np.std(local_vars),
                np.max(local_vars),
                np.percentile(local_vars, 90)
            ])
        else:
            features.extend([0, 0, 0, 0])
        
        # 3. Frequency Domain Features (8 features)
        # Simple FFT analysis
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        
        # Frequency statistics
        features.extend([
            np.mean(magnitude_spectrum),
            np.std(magnitude_spectrum),
            np.log(np.mean(magnitude_spectrum) + 1),
            np.log(np.std(magnitude_spectrum) + 1)
        ])
        
        # Energy distribution
        h, w = magnitude_spectrum.shape
        center_h, center_w = h // 2, w // 2
        
        # Low frequency energy (center region)
        quarter_h, quarter_w = h // 8, w // 8
        low_freq_region = magnitude_spectrum[
            center_h - quarter_h:center_h + quarter_h,
            center_w - quarter_w:center_w + quarter_w
        ]
        
        # High frequency energy (corners)
        high_freq_energy = (
            np.sum(magnitude_spectrum[:h//4, :w//4]) +
            np.sum(magnitude_spectrum[:h//4, -w//4:]) +
            np.sum(magnitude_spectrum[-h//4:, :w//4]) +
            np.sum(magnitude_spectrum[-h//4:, -w//4:])
        )
        
        total_energy = np.sum(magnitude_spectrum)
        
        features.extend([
            np.sum(low_freq_region) / total_energy if total_energy > 0 else 0,
            high_freq_energy / total_energy if total_energy > 0 else 0,
            np.mean(low_freq_region),
            np.std(low_freq_region)
        ])
        
        # 4. Noise Pattern Features (12 features)
        # High-pass filtering for noise
        laplacian_kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
        
        noise_maps = []
        for channel in range(3):
            # Simple convolution
            channel_data = img_array[:, :, channel]
            h, w = channel_data.shape
            noise_map = np.zeros((h-2, w-2))
            
            for i in range(1, h-1):
                for j in range(1, w-1):
                    patch = channel_data[i-1:i+2, j-1:j+2]
                    noise_map[i-1, j-1] = np.sum(patch * laplacian_kernel)
            
            noise_maps.append(noise_map)
            
            # Noise statistics
            features.extend([
                np.std(noise_map),
                np.mean(np.abs(noise_map)),
                np.percentile(np.abs(noise_map), 95),
                np.var(noise_map)
            ])
        
        # 5. Pixel Value Distribution Features (8 features)
        # Histogram analysis
        for channel in range(3):
            channel_data = img_array[:, :, channel].flatten()
            
            # Histogram uniformity
            hist, _ = np.histogram(channel_data, bins=32, range=(0, 255))
            hist = hist.astype(float) / np.sum(hist)
            
            # Entropy approximation
            entropy = -np.sum(hist * np.log(hist + 1e-10))
            
            features.extend([
                entropy,
                np.var(hist)  # Histogram variance
            ])
        
        # Overall uniformity
        all_pixels = img_array.flatten()
        hist_all, _ = np.histogram(all_pixels, bins=64, range=(0, 255))
        hist_all = hist_all.astype(float) / np.sum(hist_all)
        entropy_all = -np.sum(hist_all * np.log(hist_all + 1e-10))
        
        features.extend([
            entropy_all,
            np.var(hist_all)
        ])
        
        # 6. Compression Artifact Features (8 features)
        # Block boundary analysis (8x8 blocks typical for JPEG)
        block_size = 8
        h, w = gray.shape
        
        # Horizontal block boundaries
        h_boundary_diffs = []
        for i in range(block_size, h, block_size):
            if i < h:
                diff = np.mean(np.abs(gray[i, :] - gray[i-1, :]))
                h_boundary_diffs.append(diff)
        
        # Vertical block boundaries
        v_boundary_diffs = []
        for j in range(block_size, w, block_size):
            if j < w:
                diff = np.mean(np.abs(gray[:, j] - gray[:, j-1]))
                v_boundary_diffs.append(diff)
        
        # Non-boundary differences (for comparison)
        h_non_boundary_diffs = []
        for i in range(1, h):
            if i % block_size != 0:
                diff = np.mean(np.abs(gray[i, :] - gray[i-1, :]))
                h_non_boundary_diffs.append(diff)
        
        v_non_boundary_diffs = []
        for j in range(1, w):
            if j % block_size != 0:
                diff = np.mean(np.abs(gray[:, j] - gray[:, j-1]))
                v_non_boundary_diffs.append(diff)
        
        # Blocking artifact measures
        features.extend([
            np.mean(h_boundary_diffs) if h_boundary_diffs else 0,
            np.mean(v_boundary_diffs) if v_boundary_diffs else 0,
            np.mean(h_non_boundary_diffs) if h_non_boundary_diffs else 0,
            np.mean(v_non_boundary_diffs) if v_non_boundary_diffs else 0,
            (np.mean(h_boundary_diffs) / np.mean(h_non_boundary_diffs)) if (h_boundary_diffs and h_non_boundary_diffs and np.mean(h_non_boundary_diffs) > 0) else 1,
            (np.mean(v_boundary_diffs) / np.mean(v_non_boundary_diffs)) if (v_boundary_diffs and v_non_boundary_diffs and np.mean(v_non_boundary_diffs) > 0) else 1,
            np.std(h_boundary_diffs) if h_boundary_diffs else 0,
            np.std(v_boundary_diffs) if v_boundary_diffs else 0
        ])
        
        return np.array(features, dtype=np.float32)

def get_forensic_feature_names() -> List[str]:
    """Get names for all forensic features."""
    names = []
    
    # Color distribution (12)
    for channel in ['R', 'G', 'B']:
        names.extend([
            f'color_dist_{channel}_mean',
            f'color_dist_{channel}_std', 
            f'color_dist_{channel}_median',
            f'color_dist_{channel}_q25'
        ])
    
    # Texture and edge features (16)
    names.extend([
        'h_grad_mean', 'h_grad_std', 'h_grad_max', 'h_grad_p95',
        'v_grad_mean', 'v_grad_std', 'v_grad_max', 'v_grad_p95',
        'd_grad_mean', 'd_grad_std', 'd_grad_max', 'd_grad_p95',
        'local_var_mean', 'local_var_std', 'local_var_max', 'local_var_p90'
    ])
    
    # Frequency domain (8)
    names.extend([
        'freq_magnitude_mean', 'freq_magnitude_std', 'freq_log_mean', 'freq_log_std',
        'low_freq_ratio', 'high_freq_ratio', 'low_freq_mean', 'low_freq_std'
    ])
    
    # Noise patterns (12)
    for channel in ['R', 'G', 'B']:
        names.extend([
            f'noise_{channel}_std', f'noise_{channel}_mean_abs',
            f'noise_{channel}_p95', f'noise_{channel}_var'
        ])
    
    # Pixel distribution (8)
    for channel in ['R', 'G', 'B']:
        names.extend([f'hist_{channel}_entropy', f'hist_{channel}_var'])
    names.extend(['hist_all_entropy', 'hist_all_var'])
    
    # Compression artifacts (8)
    names.extend([
        'h_boundary_mean', 'v_boundary_mean', 'h_non_boundary_mean', 'v_non_boundary_mean',
        'h_boundary_ratio', 'v_boundary_ratio', 'h_boundary_std', 'v_boundary_std'
    ])
    
    return names

def main():
    """Extract forensic features from all processed images."""
    print("🔍 Starting Simplified Forensic Feature Extraction")
    print("=" * 55)
    
    start_time = time.time()
    
    # Load existing features to get image paths
    existing_features_path = Path("data/features/extracted_features.npz")
    if not existing_features_path.exists():
        print("❌ No existing features found. Run the main pipeline first.")
        return 1
    
    # Load existing data
    existing_data = np.load(existing_features_path)
    existing_paths = existing_data['paths']
    existing_labels = existing_data['labels']
    
    print(f"📸 Processing {len(existing_paths)} images for forensic features...")
    
    # Extract forensic features
    all_forensic_features = []
    processed_count = 0
    failed_count = 0
    total_images = len(existing_paths)
    
    print(f"🔄 Starting feature extraction...")
    
    for i, img_path_str in enumerate(existing_paths):
        try:
            img_path = Path(img_path_str)
            if img_path.exists():
                forensic_features = extract_forensic_features(img_path)
                all_forensic_features.append(forensic_features)
                processed_count += 1
            else:
                # Add zeros for missing image
                all_forensic_features.append(np.zeros(64, dtype=np.float32))  # Expected 64 forensic features
                failed_count += 1
                
        except Exception as e:
            logger.error(f"Failed to process {img_path_str}: {e}")
            all_forensic_features.append(np.zeros(64, dtype=np.float32))
            failed_count += 1
        
        # Progress reporting
        current_progress = i + 1
        if current_progress % 50 == 0 or current_progress == total_images:
            percentage = (current_progress / total_images) * 100
            elapsed_time = time.time() - start_time
            rate = current_progress / elapsed_time if elapsed_time > 0 else 0
            remaining = total_images - current_progress
            eta_seconds = remaining / rate if rate > 0 else 0
            eta_minutes = eta_seconds / 60
            
            print(f"   📊 Progress: {current_progress}/{total_images} ({percentage:.1f}%) | "
                  f"✅ Success: {processed_count} | ❌ Failed: {failed_count} | "
                  f"⚡ Rate: {rate:.1f} img/s | ⏱️  ETA: {eta_minutes:.1f}m")
    
    # Convert to numpy array
    forensic_features_array = np.array(all_forensic_features)
    
    print(f"\n✅ Forensic feature extraction completed:")
    print(f"   Processed: {processed_count}/{len(existing_paths)} images")
    print(f"   Failed: {failed_count}")
    print(f"   Feature dimensions: {forensic_features_array.shape}")
    
    # Save forensic features
    forensic_features_path = Path("features/forensic_features.npz")
    forensic_features_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        forensic_features_path,
        features=forensic_features_array,
        labels=existing_labels,
        paths=existing_paths,
        feature_names=get_forensic_feature_names()
    )
    
    print(f"💾 Forensic features saved to: {forensic_features_path}")
    
    # Combine with existing features
    existing_features = existing_data['features']
    existing_feature_names = existing_data['feature_names']
    
    combined_features = np.hstack([existing_features, forensic_features_array])
    combined_feature_names = list(existing_feature_names) + get_forensic_feature_names()
    
    # Save combined features
    combined_features_path = Path("features/combined_features.npz")
    np.savez_compressed(
        combined_features_path,
        features=combined_features,
        labels=existing_labels,
        paths=existing_paths,
        feature_names=combined_feature_names
    )
    
    print(f"💾 Combined features saved to: {combined_features_path}")
    print(f"   Total features: {combined_features.shape[1]} ({len(existing_feature_names)} basic + {len(get_forensic_feature_names())} forensic)")
    
    # Summary
    total_time = time.time() - start_time
    print(f"\n✨ Forensic feature extraction completed!")
    print(f"⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"📊 Feature breakdown:")
    print(f"   Basic features: {len(existing_feature_names)}")
    print(f"   Forensic features: {len(get_forensic_feature_names())}")
    print(f"   Total features: {combined_features.shape[1]}")
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)