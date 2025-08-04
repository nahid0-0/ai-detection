"""
Forensic feature extraction module for AI detection pipeline.

This module provides robust handcrafted forensic feature extraction including
noise analysis, texture features, frequency domain analysis, and edge detection
with comprehensive error handling and parallel processing.
"""

import logging
import time
import warnings
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Any
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp

try:
    import numpy as np
    import cv2
    from PIL import Image
    from scipy import ndimage, fftpack
    from scipy.stats import entropy
    from skimage import feature, filters, measure
    from skimage.feature import graycomatrix, graycoprops
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: SciPy/scikit-image not available. Forensic feature extraction will be limited.")

from ..core.base_classes import BaseFeatureExtractor, FeatureResult
from ..core.exceptions import FeatureExtractionError
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class ForensicFeatureConfig:
    """Configuration for forensic feature extraction."""
    feature_types: List[str] = field(default_factory=lambda: ['noise', 'texture', 'frequency', 'edge', 'color'])
    
    # Noise analysis parameters
    noise_patch_size: int = 8
    noise_overlap: float = 0.5
    
    # Texture analysis parameters
    glcm_distances: List[int] = field(default_factory=lambda: [1, 2, 3])
    glcm_angles: List[float] = field(default_factory=lambda: [0, 45, 90, 135])
    glcm_levels: int = 256
    
    # Gabor filter parameters
    gabor_frequencies: List[float] = field(default_factory=lambda: [0.1, 0.3, 0.5])
    gabor_orientations: List[float] = field(default_factory=lambda: [0, 45, 90, 135])
    
    # Frequency analysis parameters
    dct_block_size: int = 8
    fft_bins: int = 64
    
    # Edge detection parameters
    edge_methods: List[str] = field(default_factory=lambda: ['canny', 'sobel', 'laplacian'])
    
    # Processing parameters
    num_workers: int = 4
    validate_features: bool = True
    normalize_features: bool = True
    handle_grayscale: bool = True
    
    def __post_init__(self):
        """Validate configuration parameters."""
        if not self.feature_types:
            raise ValueError("At least one feature type must be specified")
        
        valid_types = {'noise', 'texture', 'frequency', 'edge', 'color'}
        invalid_types = set(self.feature_types) - valid_types
        if invalid_types:
            raise ValueError(f"Invalid feature types: {invalid_types}")


@dataclass
class ForensicFeatureStats:
    """Statistics for forensic feature extraction operations."""
    total_images: int = 0
    successful_extractions: int = 0
    failed_extractions: int = 0
    total_processing_time: float = 0.0
    feature_extraction_times: Dict[str, float] = field(default_factory=dict)
    feature_dimensions: Dict[str, int] = field(default_factory=dict)
    total_feature_dimensions: int = 0
    error_distribution: Dict[str, int] = field(default_factory=dict)
    
    @property
    def success_rate(self) -> float:
        """Calculate extraction success rate."""
        return (self.successful_extractions / self.total_images * 100) if self.total_images > 0 else 0.0
    
    @property
    def average_time_per_image(self) -> float:
        """Calculate average processing time per image."""
        return self.total_processing_time / self.total_images if self.total_images > 0 else 0.0


class ForensicFeatureExtractor(BaseFeatureExtractor):
    """
    Robust forensic feature extractor with comprehensive error handling.
    
    Features:
    - Noise analysis using patch-based statistics
    - Texture features using GLCM and Gabor filters
    - Frequency domain analysis with DCT and FFT
    - Edge detection using multiple methods
    - Color space analysis and statistics
    - Parallel processing for performance
    - Comprehensive error handling and validation
    - Feature normalization and quality checks
    """
    
    def __init__(self, config: Optional[ForensicFeatureConfig] = None):
        """
        Initialize ForensicFeatureExtractor with configuration.
        
        Args:
            config: ForensicFeatureConfig object with extraction parameters
        """
        if not SCIPY_AVAILABLE:
            logger.warning("SciPy/scikit-image not available. Some features may be limited.")
        
        self.config = config or ForensicFeatureConfig()
        
        # Validate number of workers
        max_workers = mp.cpu_count()
        if self.config.num_workers > max_workers:
            logger.warning(f"Requested {self.config.num_workers} workers, but only {max_workers} CPUs available")
            self.config.num_workers = max_workers
        
        logger.info(f"ForensicFeatureExtractor initialized with features: {self.config.feature_types}")
    
    def extract_features(self, image_path: Union[str, Path]) -> FeatureResult:
        """
        Extract forensic features from a single image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            FeatureResult with extracted features
        """
        start_time = time.time()
        image_path = Path(image_path)
        
        result = FeatureResult(input_path=image_path)
        
        try:
            # Load and preprocess image
            image = self._load_image(image_path)
            if image is None:
                result.error_message = "Failed to load image"
                return result
            
            # Extract features by type
            all_features = []
            feature_names = []
            
            for feature_type in self.config.feature_types:
                try:
                    features, names = self._extract_feature_type(image, feature_type)
                    if features is not None and len(features) > 0:
                        all_features.extend(features)
                        feature_names.extend(names)
                except Exception as e:
                    logger.warning(f"Failed to extract {feature_type} features from {image_path}: {e}")
                    continue
            
            if all_features:
                # Combine all features
                combined_features = np.array(all_features, dtype=np.float64)
                
                # Validate features
                if self.config.validate_features:
                    if not self._validate_features(combined_features):
                        result.error_message = "Feature validation failed"
                        return result
                
                # Normalize features if requested
                if self.config.normalize_features:
                    combined_features = self._normalize_features(combined_features)
                
                result.features = combined_features
                result.feature_names = feature_names
            else:
                result.error_message = "No features could be extracted"
        
        except Exception as e:
            result.error_message = f"Feature extraction failed: {str(e)}"
            logger.error(f"Error extracting features from {image_path}: {e}", exc_info=True)
        
        finally:
            result.processing_time = time.time() - start_time
        
        return result
    
    def _load_image(self, image_path: Path) -> Optional[np.ndarray]:
        """
        Load image with error handling and format conversion.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Image array or None if loading failed
        """
        try:
            # Try PIL first
            with Image.open(image_path) as img:
                # Convert to RGB if needed
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Convert to numpy array
                image = np.array(img)
                
                # Validate image dimensions
                if len(image.shape) not in [2, 3]:
                    logger.error(f"Invalid image dimensions: {image.shape}")
                    return None
                
                # Ensure proper data type
                if image.dtype != np.uint8:
                    image = image.astype(np.uint8)
                
                return image
                
        except Exception as pil_error:
            logger.debug(f"PIL failed to load {image_path}: {pil_error}")
            
            # Try OpenCV as fallback
            try:
                image = cv2.imread(str(image_path))
                if image is not None:
                    # Convert BGR to RGB
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    return image
            except Exception as cv_error:
                logger.debug(f"OpenCV failed to load {image_path}: {cv_error}")
        
        return None
    
    def _extract_feature_type(self, image: np.ndarray, feature_type: str) -> Tuple[Optional[List[float]], List[str]]:
        """
        Extract specific type of forensic features.
        
        Args:
            image: Input image array
            feature_type: Type of features to extract
            
        Returns:
            Tuple of (feature values, feature names)
        """
        try:
            if feature_type == 'noise':
                return self._extract_noise_features(image)
            elif feature_type == 'texture':
                return self._extract_texture_features(image)
            elif feature_type == 'frequency':
                return self._extract_frequency_features(image)
            elif feature_type == 'edge':
                return self._extract_edge_features(image)
            elif feature_type == 'color':
                return self._extract_color_features(image)
            else:
                logger.warning(f"Unknown feature type: {feature_type}")
                return None, []
                
        except Exception as e:
            logger.error(f"Error extracting {feature_type} features: {e}")
            return None, []
    
    def _extract_noise_features(self, image: np.ndarray) -> Tuple[List[float], List[str]]:
        """
        Extract noise-based features using patch analysis.
        
        Args:
            image: Input image array
            
        Returns:
            Tuple of (noise features, feature names)
        """
        features = []
        names = []
        
        # Convert to grayscale for noise analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        gray = gray.astype(np.float64)
        
        # Patch-based noise analysis
        patch_size = self.config.noise_patch_size
        overlap = self.config.noise_overlap
        step = max(1, int(patch_size * (1 - overlap)))
        
        patch_variances = []
        patch_means = []
        
        h, w = gray.shape
        for y in range(0, h - patch_size + 1, step):
            for x in range(0, w - patch_size + 1, step):
                patch = gray[y:y+patch_size, x:x+patch_size]
                
                if patch.size > 0:
                    patch_variances.append(np.var(patch))
                    patch_means.append(np.mean(patch))
        
        if patch_variances:
            # Statistical measures of patch variances
            features.extend([
                np.mean(patch_variances),
                np.std(patch_variances),
                np.median(patch_variances),
                np.percentile(patch_variances, 25),
                np.percentile(patch_variances, 75)
            ])
            names.extend([
                'noise_var_mean', 'noise_var_std', 'noise_var_median',
                'noise_var_q25', 'noise_var_q75'
            ])
            
            # Statistical measures of patch means
            features.extend([
                np.mean(patch_means),
                np.std(patch_means),
                np.median(patch_means)
            ])
            names.extend(['noise_mean_mean', 'noise_mean_std', 'noise_mean_median'])
        
        # High-frequency noise estimation
        try:
            # Apply high-pass filter
            kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
            high_freq = cv2.filter2D(gray, -1, kernel)
            
            features.extend([
                np.mean(np.abs(high_freq)),
                np.std(high_freq),
                np.percentile(np.abs(high_freq), 95)
            ])
            names.extend(['noise_highfreq_mean', 'noise_highfreq_std', 'noise_highfreq_p95'])
            
        except Exception as e:
            logger.debug(f"High-frequency noise analysis failed: {e}")
        
        return features, names
    
    def _extract_texture_features(self, image: np.ndarray) -> Tuple[List[float], List[str]]:
        """
        Extract texture features using GLCM and Gabor filters.
        
        Args:
            image: Input image array
            
        Returns:
            Tuple of (texture features, feature names)
        """
        features = []
        names = []
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # GLCM features
        try:
            # Reduce gray levels for GLCM computation
            gray_reduced = (gray // (256 // self.config.glcm_levels)).astype(np.uint8)
            
            # Compute GLCM for different distances and angles
            distances = self.config.glcm_distances
            angles = [np.radians(a) for a in self.config.glcm_angles]
            
            glcm = graycomatrix(
                gray_reduced, 
                distances=distances, 
                angles=angles, 
                levels=self.config.glcm_levels,
                symmetric=True, 
                normed=True
            )
            
            # Extract GLCM properties
            properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy']
            
            for prop in properties:
                try:
                    prop_values = graycoprops(glcm, prop)
                    features.extend([
                        np.mean(prop_values),
                        np.std(prop_values),
                        np.max(prop_values),
                        np.min(prop_values)
                    ])
                    names.extend([
                        f'glcm_{prop}_mean', f'glcm_{prop}_std',
                        f'glcm_{prop}_max', f'glcm_{prop}_min'
                    ])
                except Exception as e:
                    logger.debug(f"GLCM property {prop} computation failed: {e}")
                    
        except Exception as e:
            logger.debug(f"GLCM computation failed: {e}")
        
        # Gabor filter features
        try:
            gray_float = gray.astype(np.float64) / 255.0
            
            for freq in self.config.gabor_frequencies:
                for angle in self.config.gabor_orientations:
                    try:
                        # Apply Gabor filter
                        real, _ = filters.gabor(gray_float, frequency=freq, theta=np.radians(angle))
                        
                        # Extract statistics
                        features.extend([
                            np.mean(np.abs(real)),
                            np.std(real),
                            np.mean(real**2)  # Energy
                        ])
                        names.extend([
                            f'gabor_f{freq}_a{angle}_mean',
                            f'gabor_f{freq}_a{angle}_std',
                            f'gabor_f{freq}_a{angle}_energy'
                        ])
                        
                    except Exception as e:
                        logger.debug(f"Gabor filter (freq={freq}, angle={angle}) failed: {e}")
                        
        except Exception as e:
            logger.debug(f"Gabor filter computation failed: {e}")
        
        # Local Binary Pattern (LBP)
        try:
            radius = 3
            n_points = 8 * radius
            lbp = feature.local_binary_pattern(gray, n_points, radius, method='uniform')
            
            # LBP histogram
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
            lbp_hist = lbp_hist.astype(np.float64)
            lbp_hist /= (lbp_hist.sum() + 1e-10)  # Normalize
            
            # Extract LBP statistics
            features.extend([
                np.mean(lbp_hist),
                np.std(lbp_hist),
                entropy(lbp_hist + 1e-10)  # Add small value to avoid log(0)
            ])
            names.extend(['lbp_hist_mean', 'lbp_hist_std', 'lbp_entropy'])
            
        except Exception as e:
            logger.debug(f"LBP computation failed: {e}")
        
        return features, names    
    
def _extract_frequency_features(self, image: np.ndarray) -> Tuple[List[float], List[str]]:
        """
        Extract frequency domain features using DCT and FFT.
        
        Args:
            image: Input image array
            
        Returns:
            Tuple of (frequency features, feature names)
        """
        features = []
        names = []
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        gray = gray.astype(np.float64)
        
        # DCT-based features (fixed implementation)
        try:
            block_size = self.config.dct_block_size
            h, w = gray.shape
            
            # Ensure image dimensions are compatible with block size
            h_blocks = h // block_size
            w_blocks = w // block_size
            
            if h_blocks > 0 and w_blocks > 0:
                # Crop image to fit exact blocks
                gray_cropped = gray[:h_blocks*block_size, :w_blocks*block_size]
                
                dct_coeffs = []
                
                # Process image in blocks
                for i in range(0, h_blocks*block_size, block_size):
                    for j in range(0, w_blocks*block_size, block_size):
                        block = gray_cropped[i:i+block_size, j:j+block_size]
                        
                        # Apply DCT to block
                        dct_block = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')
                        
                        # Extract coefficients (excluding DC component)
                        coeffs = dct_block.flatten()[1:]  # Skip DC component
                        dct_coeffs.extend(coeffs)
                
                if dct_coeffs:
                    dct_coeffs = np.array(dct_coeffs)
                    
                    # Statistical measures of DCT coefficients
                    features.extend([
                        np.mean(np.abs(dct_coeffs)),
                        np.std(dct_coeffs),
                        np.mean(dct_coeffs**2),  # Energy
                        np.percentile(np.abs(dct_coeffs), 90),
                        np.percentile(np.abs(dct_coeffs), 95)
                    ])
                    names.extend([
                        'dct_mean_abs', 'dct_std', 'dct_energy',
                        'dct_p90', 'dct_p95'
                    ])
                    
                    # Low, mid, high frequency energy
                    total_coeffs = len(dct_coeffs)
                    low_end = total_coeffs // 3
                    mid_end = 2 * total_coeffs // 3
                    
                    low_freq_energy = np.mean(dct_coeffs[:low_end]**2)
                    mid_freq_energy = np.mean(dct_coeffs[low_end:mid_end]**2)
                    high_freq_energy = np.mean(dct_coeffs[mid_end:]**2)
                    
                    features.extend([low_freq_energy, mid_freq_energy, high_freq_energy])
                    names.extend(['dct_low_energy', 'dct_mid_energy', 'dct_high_energy'])
                    
        except Exception as e:
            logger.debug(f"DCT computation failed: {e}")
        
        # FFT-based features
        try:
            # Apply 2D FFT
            fft = np.fft.fft2(gray)
            fft_shift = np.fft.fftshift(fft)
            magnitude = np.abs(fft_shift)
            
            # Radial frequency analysis
            h, w = magnitude.shape
            center_y, center_x = h // 2, w // 2
            
            # Create radial distance matrix
            y, x = np.ogrid[:h, :w]
            distances = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            
            # Bin frequencies radially
            max_radius = min(center_x, center_y)
            bins = np.linspace(0, max_radius, self.config.fft_bins + 1)
            
            radial_profile = []
            for i in range(len(bins) - 1):
                mask = (distances >= bins[i]) & (distances < bins[i + 1])
                if np.any(mask):
                    radial_profile.append(np.mean(magnitude[mask]))
                else:
                    radial_profile.append(0.0)
            
            # Extract statistics from radial profile
            radial_profile = np.array(radial_profile)
            features.extend([
                np.mean(radial_profile),
                np.std(radial_profile),
                np.max(radial_profile),
                np.argmax(radial_profile) / len(radial_profile)  # Normalized peak frequency
            ])
            names.extend(['fft_radial_mean', 'fft_radial_std', 'fft_radial_max', 'fft_peak_freq'])
            
            # Frequency domain energy in different bands
            total_energy = np.sum(magnitude**2)
            low_freq_mask = distances <= max_radius * 0.3
            mid_freq_mask = (distances > max_radius * 0.3) & (distances <= max_radius * 0.7)
            high_freq_mask = distances > max_radius * 0.7
            
            low_energy = np.sum(magnitude[low_freq_mask]**2) / total_energy if total_energy > 0 else 0
            mid_energy = np.sum(magnitude[mid_freq_mask]**2) / total_energy if total_energy > 0 else 0
            high_energy = np.sum(magnitude[high_freq_mask]**2) / total_energy if total_energy > 0 else 0
            
            features.extend([low_energy, mid_energy, high_energy])
            names.extend(['fft_low_energy', 'fft_mid_energy', 'fft_high_energy'])
            
        except Exception as e:
            logger.debug(f"FFT computation failed: {e}")
        
        return features, names
    
    def _extract_edge_features(self, image: np.ndarray) -> Tuple[List[float], List[str]]:
        """
        Extract edge-based features using multiple edge detection methods.
        
        Args:
            image: Input image array
            
        Returns:
            Tuple of (edge features, feature names)
        """
        features = []
        names = []
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Canny edge detection
        if 'canny' in self.config.edge_methods:
            try:
                # Automatic threshold selection
                sigma = 0.33
                median = np.median(gray)
                lower = int(max(0, (1.0 - sigma) * median))
                upper = int(min(255, (1.0 + sigma) * median))
                
                edges_canny = cv2.Canny(gray, lower, upper)
                
                # Edge statistics
                edge_density = np.sum(edges_canny > 0) / edges_canny.size
                edge_mean = np.mean(edges_canny)
                
                features.extend([edge_density, edge_mean])
                names.extend(['canny_edge_density', 'canny_edge_mean'])
                
                # Edge direction analysis
                if np.sum(edges_canny) > 0:
                    # Compute gradients
                    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                    
                    # Edge orientations
                    orientations = np.arctan2(grad_y, grad_x)
                    edge_orientations = orientations[edges_canny > 0]
                    
                    if len(edge_orientations) > 0:
                        # Circular statistics for orientations
                        features.extend([
                            np.mean(np.cos(2 * edge_orientations)),
                            np.mean(np.sin(2 * edge_orientations)),
                            np.std(edge_orientations)
                        ])
                        names.extend(['canny_orient_cos', 'canny_orient_sin', 'canny_orient_std'])
                
            except Exception as e:
                logger.debug(f"Canny edge detection failed: {e}")
        
        # Sobel edge detection
        if 'sobel' in self.config.edge_methods:
            try:
                grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                
                # Gradient magnitude
                grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
                
                features.extend([
                    np.mean(grad_magnitude),
                    np.std(grad_magnitude),
                    np.percentile(grad_magnitude, 95)
                ])
                names.extend(['sobel_grad_mean', 'sobel_grad_std', 'sobel_grad_p95'])
                
                # Gradient direction consistency
                grad_direction = np.arctan2(grad_y, grad_x)
                direction_consistency = np.std(grad_direction)
                features.append(direction_consistency)
                names.append('sobel_direction_consistency')
                
            except Exception as e:
                logger.debug(f"Sobel edge detection failed: {e}")
        
        # Laplacian edge detection
        if 'laplacian' in self.config.edge_methods:
            try:
                laplacian = cv2.Laplacian(gray, cv2.CV_64F)
                
                features.extend([
                    np.mean(np.abs(laplacian)),
                    np.std(laplacian),
                    np.var(laplacian)
                ])
                names.extend(['laplacian_mean_abs', 'laplacian_std', 'laplacian_var'])
                
            except Exception as e:
                logger.debug(f"Laplacian edge detection failed: {e}")
        
        return features, names
    
    def _extract_color_features(self, image: np.ndarray) -> Tuple[List[float], List[str]]:
        """
        Extract color-based features and statistics.
        
        Args:
            image: Input image array
            
        Returns:
            Tuple of (color features, feature names)
        """
        features = []
        names = []
        
        # Handle grayscale images
        if len(image.shape) == 2:
            if self.config.handle_grayscale:
                # Convert to 3-channel for consistency
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                return features, names
        
        # RGB channel statistics
        try:
            for i, channel in enumerate(['R', 'G', 'B']):
                channel_data = image[:, :, i].astype(np.float64)
                
                features.extend([
                    np.mean(channel_data),
                    np.std(channel_data),
                    np.median(channel_data),
                    np.percentile(channel_data, 25),
                    np.percentile(channel_data, 75)
                ])
                names.extend([
                    f'{channel}_mean', f'{channel}_std', f'{channel}_median',
                    f'{channel}_q25', f'{channel}_q75'
                ])
            
            # Cross-channel correlations
            r_channel = image[:, :, 0].flatten()
            g_channel = image[:, :, 1].flatten()
            b_channel = image[:, :, 2].flatten()
            
            rg_corr = np.corrcoef(r_channel, g_channel)[0, 1]
            rb_corr = np.corrcoef(r_channel, b_channel)[0, 1]
            gb_corr = np.corrcoef(g_channel, b_channel)[0, 1]
            
            # Handle NaN correlations
            rg_corr = 0.0 if np.isnan(rg_corr) else rg_corr
            rb_corr = 0.0 if np.isnan(rb_corr) else rb_corr
            gb_corr = 0.0 if np.isnan(gb_corr) else gb_corr
            
            features.extend([rg_corr, rb_corr, gb_corr])
            names.extend(['RG_correlation', 'RB_correlation', 'GB_correlation'])
            
        except Exception as e:
            logger.debug(f"RGB statistics computation failed: {e}")
        
        # HSV color space analysis
        try:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            
            for i, channel in enumerate(['H', 'S', 'V']):
                channel_data = hsv[:, :, i].astype(np.float64)
                
                features.extend([
                    np.mean(channel_data),
                    np.std(channel_data)
                ])
                names.extend([f'HSV_{channel}_mean', f'HSV_{channel}_std'])
            
            # Color histogram features
            hist_r = cv2.calcHist([image], [0], None, [32], [0, 256])
            hist_g = cv2.calcHist([image], [1], None, [32], [0, 256])
            hist_b = cv2.calcHist([image], [2], None, [32], [0, 256])
            
            # Normalize histograms
            hist_r = hist_r.flatten() / (hist_r.sum() + 1e-10)
            hist_g = hist_g.flatten() / (hist_g.sum() + 1e-10)
            hist_b = hist_b.flatten() / (hist_b.sum() + 1e-10)
            
            # Histogram entropy
            features.extend([
                entropy(hist_r + 1e-10),
                entropy(hist_g + 1e-10),
                entropy(hist_b + 1e-10)
            ])
            names.extend(['R_hist_entropy', 'G_hist_entropy', 'B_hist_entropy'])
            
        except Exception as e:
            logger.debug(f"HSV/histogram computation failed: {e}")
        
        return features, names
    
    def _validate_features(self, features: np.ndarray) -> bool:
        """
        Validate extracted features for quality.
        
        Args:
            features: Feature array to validate
            
        Returns:
            True if features are valid, False otherwise
        """
        try:
            # Check for NaN or infinite values
            if not np.isfinite(features).all():
                nan_count = np.sum(~np.isfinite(features))
                logger.warning(f"Features contain {nan_count} NaN or infinite values")
                
                # Replace NaN/inf with zeros
                features[~np.isfinite(features)] = 0.0
            
            # Check if features are all zeros
            if np.all(features == 0):
                logger.warning("All features are zero")
                return False
            
            # Check feature dimensionality
            if len(features) == 0:
                logger.warning("Empty feature vector")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Feature validation error: {e}")
            return False
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """
        Normalize features using robust scaling.
        
        Args:
            features: Feature array to normalize
            
        Returns:
            Normalized feature array
        """
        try:
            # Use robust scaling (median and IQR)
            median = np.median(features)
            q75 = np.percentile(features, 75)
            q25 = np.percentile(features, 25)
            iqr = q75 - q25
            
            if iqr > 1e-10:
                normalized = (features - median) / iqr
            else:
                # Fallback to standard normalization
                std = np.std(features)
                if std > 1e-10:
                    normalized = (features - np.mean(features)) / std
                else:
                    normalized = features
            
            return normalized
            
        except Exception as e:
            logger.warning(f"Feature normalization failed: {e}")
            return features
    
    def batch_extract(self, 
                     image_paths: List[Union[str, Path]], 
                     show_progress: bool = True) -> Tuple[List[FeatureResult], ForensicFeatureStats]:
        """
        Extract forensic features from multiple images using parallel processing.
        
        Args:
            image_paths: List of paths to image files
            show_progress: Whether to show progress updates
            
        Returns:
            Tuple of (feature results list, extraction statistics)
        """
        start_time = time.time()
        image_paths = [Path(p) for p in image_paths]
        
        logger.info(f"Starting batch forensic feature extraction for {len(image_paths)} images")
        
        # Initialize statistics
        stats = ForensicFeatureStats(total_images=len(image_paths))
        
        results = []
        
        # Process images in parallel
        with ThreadPoolExecutor(max_workers=self.config.num_workers) as executor:
            # Submit all tasks
            future_to_path = {
                executor.submit(self.extract_features, path): path 
                for path in image_paths
            }
            
            # Collect results
            completed = 0
            for future in as_completed(future_to_path):
                path = future_to_path[future]
                
                try:
                    result = future.result()
                    results.append(result)
                    
                    # Update statistics
                    if result.success and result.features is not None:
                        stats.successful_extractions += 1
                        if stats.total_feature_dimensions == 0:
                            stats.total_feature_dimensions = len(result.features)
                    else:
                        stats.failed_extractions += 1
                        if result.error_message:
                            error_type = result.error_message.split(':')[0]
                            stats.error_distribution[error_type] = stats.error_distribution.get(error_type, 0) + 1
                    
                except Exception as e:
                    # Create error result for failed task
                    error_result = FeatureResult(
                        input_path=path,
                        error_message=f"Task execution failed: {str(e)}",
                        processing_time=0.0
                    )
                    results.append(error_result)
                    stats.failed_extractions += 1
                    
                    error_type = type(e).__name__
                    stats.error_distribution[error_type] = stats.error_distribution.get(error_type, 0) + 1
                    
                    logger.error(f"Task failed for {path}: {e}")
                
                completed += 1
                if show_progress and completed % 50 == 0:
                    logger.info(f"Processed {completed}/{len(image_paths)} images "
                               f"({completed/len(image_paths)*100:.1f}%)")
        
        # Finalize statistics
        stats.total_processing_time = time.time() - start_time
        
        logger.info(f"Batch extraction completed: {stats.successful_extractions}/{stats.total_images} successful "
                   f"({stats.success_rate:.1f}%) in {stats.total_processing_time:.2f}s")
        
        return results, stats
    
    def generate_extraction_report(self, 
                                 stats: ForensicFeatureStats, 
                                 output_path: Optional[Path] = None) -> Dict:
        """
        Generate comprehensive forensic feature extraction report.
        
        Args:
            stats: ForensicFeatureStats from extraction operation
            output_path: Optional path to save report as JSON
            
        Returns:
            Dictionary containing the extraction report
        """
        report = {
            'summary': {
                'total_images': stats.total_images,
                'successful_extractions': stats.successful_extractions,
                'failed_extractions': stats.failed_extractions,
                'success_rate': f"{stats.success_rate:.2f}%",
                'total_processing_time': f"{stats.total_processing_time:.2f}s",
                'average_time_per_image': f"{stats.average_time_per_image:.4f}s"
            },
            'feature_statistics': {
                'total_feature_dimensions': stats.total_feature_dimensions,
                'feature_types_extracted': self.config.feature_types,
                'normalize_features': self.config.normalize_features,
                'validate_features': self.config.validate_features
            },
            'processing_configuration': {
                'num_workers': self.config.num_workers,
                'noise_patch_size': self.config.noise_patch_size,
                'glcm_levels': self.config.glcm_levels,
                'dct_block_size': self.config.dct_block_size,
                'fft_bins': self.config.fft_bins
            },
            'error_analysis': {
                'error_distribution': dict(stats.error_distribution),
                'total_errors': sum(stats.error_distribution.values())
            }
        }
        
        if output_path:
            import json
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Extraction report saved to {output_path}")
        
        return report


# Convenience functions
def extract_forensic_features_from_directory(directory_path: Union[str, Path],
                                           output_path: Union[str, Path],
                                           config: Optional[ForensicFeatureConfig] = None,
                                           save_format: str = 'npz') -> Tuple[List[FeatureResult], ForensicFeatureStats]:
    """
    Convenience function to extract forensic features from all images in a directory.
    
    Args:
        directory_path: Path to directory containing images
        output_path: Path to save extracted features
        config: Optional ForensicFeatureConfig for customization
        save_format: Format to save features ('npz', 'csv', 'json')
        
    Returns:
        Tuple of (feature results, extraction statistics)
    """
    directory_path = Path(directory_path)
    output_path = Path(output_path)
    
    # Create extractor
    extractor = ForensicFeatureExtractor(config)
    
    # Find all image files
    image_paths = []
    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']:
        image_paths.extend(directory_path.rglob(f'*{ext}'))
    
    logger.info(f"Found {len(image_paths)} images in {directory_path}")
    
    if not image_paths:
        logger.warning("No images found in directory")
        return [], ForensicFeatureStats()
    
    # Extract features
    results, stats = extractor.batch_extract(image_paths)
    
    # Save features if requested
    if save_format and output_path:
        from .deep_extractor import _save_features
        _save_features(results, output_path, save_format)
    
    return results, stats


def create_forensic_feature_extractor(feature_types: Optional[List[str]] = None,
                                    num_workers: int = 4,
                                    normalize_features: bool = True,
                                    **kwargs) -> ForensicFeatureExtractor:
    """
    Factory function to create a ForensicFeatureExtractor with common configurations.
    
    Args:
        feature_types: List of feature types to extract
        num_workers: Number of parallel workers
        normalize_features: Whether to normalize features
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured ForensicFeatureExtractor instance
    """
    config = ForensicFeatureConfig(
        feature_types=feature_types or ['noise', 'texture', 'frequency', 'edge', 'color'],
        num_workers=num_workers,
        normalize_features=normalize_features,
        **kwargs
    )
    
    return ForensicFeatureExtractor(config)