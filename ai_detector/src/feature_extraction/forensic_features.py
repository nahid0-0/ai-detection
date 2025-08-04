import cv2
import numpy as np
from PIL import Image
import pywt
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.filters import gabor
from scipy import ndimage
from scipy.stats import entropy
import pandas as pd
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
import pickle
from tqdm import tqdm
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ForensicFeatureExtractor:
    """Extract forensic features for AI image detection."""
    
    def __init__(self):
        """Initialize forensic feature extractor."""
        self.feature_names = []
        
    def extract_noise_features(self, image: np.ndarray) -> Dict[str, float]:
        """Extract noise-related features."""
        features = {}
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Wavelet-based noise estimation
        coeffs = pywt.wavedec2(gray, 'db1', level=3)
        noise_std = np.std(coeffs[-1])
        features['noise_std_wavelet'] = noise_std
        
        # Local noise variance
        kernel = np.ones((3, 3), np.float32) / 9
        local_mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        local_variance = cv2.filter2D((gray.astype(np.float32) - local_mean)**2, -1, kernel)
        features['noise_local_variance_mean'] = np.mean(local_variance)
        features['noise_local_variance_std'] = np.std(local_variance)
        
        # High-frequency content
        kernel_high = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
        high_freq = cv2.filter2D(gray.astype(np.float32), -1, kernel_high)
        features['high_freq_content'] = np.sum(np.abs(high_freq))
        
        return features
    
    def extract_frequency_features(self, image: np.ndarray) -> Dict[str, float]:
        """Extract frequency domain features."""
        features = {}
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # FFT analysis
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude = np.abs(fft_shift)
        
        # High-frequency content
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        radius = min(h, w) // 4
        
        # Create circular mask for high frequencies
        y, x = np.ogrid[:h, :w]
        mask = (x - center_w)**2 + (y - center_h)**2 > radius**2
        
        high_freq_magnitude = magnitude[mask]
        features['fft_high_freq_mean'] = np.mean(high_freq_magnitude)
        features['fft_high_freq_std'] = np.std(high_freq_magnitude)
        features['fft_high_freq_energy'] = np.sum(high_freq_magnitude**2)
        
        # DCT analysis
        dct = cv2.dct(gray.astype(np.float32))
        features['dct_energy'] = np.sum(dct**2)
        features['dct_entropy'] = entropy(np.abs(dct).flatten())
        
        return features
    
    def extract_texture_features(self, image: np.ndarray) -> Dict[str, float]:
        """Extract texture-based features."""
        features = {}
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Local Binary Patterns
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        lbp_hist, _ = np.histogram(lbp, bins=n_points + 2, range=(0, n_points + 2))
        lbp_hist = lbp_hist.astype(np.float32)
        lbp_hist /= (lbp_hist.sum() + 1e-7)
        
        features['lbp_entropy'] = entropy(lbp_hist)
        features['lbp_energy'] = np.sum(lbp_hist**2)
        
        # Gray Level Co-occurrence Matrix features
        distances = [1, 2, 3]
        angles = [0, 45, 90, 135]
        
        for distance in distances:
            for angle in angles:
                glcm = graycomatrix(gray, [distance], [np.radians(angle)], 
                                   levels=256, symmetric=True, normed=True)
                
                contrast = graycoprops(glcm, 'contrast')[0, 0]
                dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
                homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
                energy = graycoprops(glcm, 'energy')[0, 0]
                correlation = graycoprops(glcm, 'correlation')[0, 0]
                
                features[f'glcm_contrast_d{distance}_a{angle}'] = contrast
                features[f'glcm_dissimilarity_d{distance}_a{angle}'] = dissimilarity
                features[f'glcm_homogeneity_d{distance}_a{angle}'] = homogeneity
                features[f'glcm_energy_d{distance}_a{angle}'] = energy
                features[f'glcm_correlation_d{distance}_a{angle}'] = correlation
        
        # Gabor filter responses
        frequencies = [0.1, 0.3, 0.5]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        for freq in frequencies:
            for angle in angles:
                filt_real, filt_imag = gabor(gray, frequency=freq, theta=angle)
                features[f'gabor_magnitude_f{freq:.1f}_a{angle:.1f}'] = np.mean(np.sqrt(filt_real**2 + filt_imag**2))
        
        return features
    
    def extract_edge_features(self, image: np.ndarray) -> Dict[str, float]:
        """Extract edge and boundary features."""
        features = {}
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Sobel edges
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobelx**2 + sobely**2)
        
        features['edge_sobel_mean'] = np.mean(sobel_magnitude)
        features['edge_sobel_std'] = np.std(sobel_magnitude)
        features['edge_sobel_energy'] = np.sum(sobel_magnitude**2)
        
        # Canny edges
        canny = cv2.Canny(gray, 50, 150)
        features['edge_canny_density'] = np.sum(canny > 0) / canny.size
        
        # Edge sharpness
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        features['edge_laplacian_mean'] = np.mean(np.abs(laplacian))
        features['edge_laplacian_std'] = np.std(laplacian)
        
        return features
    
    def extract_color_features(self, image: np.ndarray) -> Dict[str, float]:
        """Extract color-based features."""
        features = {}
        
        if len(image.shape) != 3:
            return features
        
        # Color statistics
        for i, color in enumerate(['red', 'green', 'blue']):
            channel = image[:, :, i]
            features[f'color_{color}_mean'] = np.mean(channel)
            features[f'color_{color}_std'] = np.std(channel)
            features[f'color_{color}_entropy'] = entropy(channel.flatten())
        
        # Color correlations
        r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        features['color_rg_correlation'] = np.corrcoef(r.flatten(), g.flatten())[0, 1]
        features['color_rb_correlation'] = np.corrcoef(r.flatten(), b.flatten())[0, 1]
        features['color_gb_correlation'] = np.corrcoef(g.flatten(), b.flatten())[0, 1]
        
        # Color histogram features
        for i, color in enumerate(['red', 'green', 'blue']):
            hist, _ = np.histogram(image[:, :, i], bins=256, range=(0, 256))
            hist = hist.astype(np.float32)
            hist /= (hist.sum() + 1e-7)
            features[f'color_{color}_hist_entropy'] = entropy(hist)
        
        return features
    
    def extract_metadata_features(self, image_path: Path) -> Dict[str, float]:
        """Extract metadata-based features."""
        features = {}
        
        try:
            # File size
            file_size = image_path.stat().st_size
            features['file_size'] = file_size
            
            # Image format
            with Image.open(image_path) as img:
                features['image_format'] = hash(img.format) if img.format else 0
                features['image_mode'] = hash(img.mode) if img.mode else 0
                
                # Compression quality estimation (for JPEG)
                if img.format == 'JPEG':
                    # Simple compression estimation
                    features['estimated_compression'] = 1.0
                else:
                    features['estimated_compression'] = 0.0
                    
        except Exception as e:
            logger.warning(f"Error extracting metadata from {image_path}: {e}")
            features['file_size'] = 0
            features['image_format'] = 0
            features['image_mode'] = 0
            features['estimated_compression'] = 0.0
        
        return features
    
    def extract_all_features(self, image_path: Path) -> Dict[str, float]:
        """Extract all forensic features from an image."""
        try:
            # Load image
            image = np.array(Image.open(image_path))
            
            # Extract different feature types
            features = {}
            
            # Noise features
            noise_features = self.extract_noise_features(image)
            features.update(noise_features)
            
            # Frequency features
            freq_features = self.extract_frequency_features(image)
            features.update(freq_features)
            
            # Texture features
            texture_features = self.extract_texture_features(image)
            features.update(texture_features)
            
            # Edge features
            edge_features = self.extract_edge_features(image)
            features.update(edge_features)
            
            # Color features
            color_features = self.extract_color_features(image)
            features.update(color_features)
            
            # Metadata features
            metadata_features = self.extract_metadata_features(image_path)
            features.update(metadata_features)
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting features from {image_path}: {e}")
            return {}
    
    def extract_dataset_features(self, dataset_path: str, 
                                output_path: str) -> Dict:
        """Extract forensic features from entire dataset."""
        dataset_path = Path(dataset_path)
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Collect all image paths
        image_paths = []
        labels = []
        
        for split in ['train', 'val', 'test']:
            split_path = dataset_path / split
            if not split_path.exists():
                continue
            
            for category in ['real_images', 'ai_images']:
                category_path = split_path / category
                if category_path.exists():
                    files = list(category_path.glob('*.jpg')) + list(category_path.glob('*.png'))
                    files = [f for f in files if not f.name.startswith('.')]
                    
                    for file_path in files:
                        image_paths.append(file_path)
                        labels.append(0 if category == 'real_images' else 1)
        
        logger.info(f"Found {len(image_paths)} images to process")
        
        # Extract features
        all_features = []
        all_labels = []
        all_paths = []
        
        for i, (image_path, label) in enumerate(tqdm(zip(image_paths, labels), 
                                                   total=len(image_paths),
                                                   desc="Extracting forensic features")):
            features = self.extract_all_features(image_path)
            
            if features:
                all_features.append(features)
                all_labels.append(label)
                all_paths.append(str(image_path))
            
            # Save progress periodically
            if (i + 1) % 100 == 0:
                self._save_progress(all_features, all_labels, all_paths, output_path)
        
        # Final save
        self._save_progress(all_features, all_labels, all_paths, output_path)
        
        # Convert to DataFrame
        df = pd.DataFrame(all_features)
        df['label'] = all_labels
        df['path'] = all_paths
        
        # Save results
        results = {
            'features': df.drop(['label', 'path'], axis=1).values,
            'labels': np.array(all_labels),
            'paths': all_paths,
            'feature_names': list(df.drop(['label', 'path'], axis=1).columns),
            'feature_dim': len(df.columns) - 2  # Exclude label and path
        }
        
        # Save as pickle
        with open(output_path / 'forensic_features.pkl', 'wb') as f:
            pickle.dump(results, f)
        
        # Save as CSV
        df.to_csv(output_path / 'forensic_features.csv', index=False)
        
        logger.info(f"Forensic features extracted: {results['features'].shape}")
        logger.info(f"Features saved to: {output_path}")
        
        return results
    
    def _save_progress(self, features: List, labels: List, paths: List, output_path: Path):
        """Save progress during feature extraction."""
        if features:
            df_temp = pd.DataFrame(features)
            df_temp['label'] = labels
            df_temp['path'] = paths
            df_temp.to_csv(output_path / 'temp_forensic_features.csv', index=False)

def main():
    """Main function to extract forensic features."""
    # Paths
    dataset_path = "data/datasets"
    output_path = "features/forensic"
    
    # Create output directory
    os.makedirs(output_path, exist_ok=True)
    
    # Initialize feature extractor
    extractor = ForensicFeatureExtractor()
    
    # Extract features
    logger.info("Starting forensic feature extraction...")
    results = extractor.extract_dataset_features(dataset_path, output_path)
    
    # Print summary
    print(f"\n=== FORENSIC FEATURE EXTRACTION SUMMARY ===")
    print(f"Feature dimension: {results['feature_dim']}")
    print(f"Total samples: {len(results['labels'])}")
    print(f"Real images: {np.sum(results['labels'] == 0)}")
    print(f"AI images: {np.sum(results['labels'] == 1)}")
    print(f"Features saved to: {output_path}")

if __name__ == "__main__":
    main() 