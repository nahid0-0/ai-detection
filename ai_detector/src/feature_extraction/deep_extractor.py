"""
Deep feature extraction module for AI detection pipeline.

This module provides robust deep learning feature extraction using pre-trained
CNN models with batch processing, GPU acceleration, and comprehensive error handling.
"""

import logging
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Any
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings

try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    import torchvision.models as models
    from torch.utils.data import Dataset, DataLoader
    import numpy as np
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Deep feature extraction will be disabled.")

from ..core.base_classes import BaseFeatureExtractor, FeatureResult
from ..core.exceptions import FeatureExtractionError
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

# Suppress torchvision warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")


@dataclass
class DeepFeatureConfig:
    """Configuration for deep feature extraction."""
    model_name: str = 'efficientnet_b4'
    feature_layers: List[str] = field(default_factory=lambda: ['features', 'classifier'])
    input_size: Tuple[int, int] = (224, 224)
    batch_size: int = 16
    num_workers: int = 4
    device: str = 'auto'  # 'auto', 'cuda', 'cpu'
    normalize_features: bool = True
    feature_dim_limit: int = 2048  # Maximum feature dimension
    use_pretrained: bool = True
    cache_model: bool = True
    
    def __post_init__(self):
        """Validate configuration parameters."""
        if self.batch_size <= 0:
            raise ValueError("Batch size must be positive")
        if self.num_workers < 0:
            raise ValueError("Number of workers cannot be negative")
        if len(self.input_size) != 2:
            raise ValueError("Input size must be (height, width)")


@dataclass
class DeepFeatureStats:
    """Statistics for deep feature extraction operations."""
    total_images: int = 0
    successful_extractions: int = 0
    failed_extractions: int = 0
    total_processing_time: float = 0.0
    average_batch_time: float = 0.0
    feature_dimensions: int = 0
    model_load_time: float = 0.0
    gpu_used: bool = False
    memory_peak_mb: float = 0.0
    error_distribution: Dict[str, int] = field(default_factory=dict)
    
    @property
    def success_rate(self) -> float:
        """Calculate extraction success rate."""
        return (self.successful_extractions / self.total_images * 100) if self.total_images > 0 else 0.0
    
    @property
    def average_time_per_image(self) -> float:
        """Calculate average processing time per image."""
        return self.total_processing_time / self.total_images if self.total_images > 0 else 0.0


class ImageDataset(Dataset):
    """Custom dataset for batch processing images."""
    
    def __init__(self, image_paths: List[Path], transform=None):
        self.image_paths = image_paths
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Apply transforms
            if self.transform:
                image = self.transform(image)
            
            return image, str(image_path)
            
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            # Return a black image as fallback
            if self.transform:
                dummy_image = Image.new('RGB', (224, 224), (0, 0, 0))
                return self.transform(dummy_image), str(image_path)
            else:
                return None, str(image_path)


class DeepFeatureExtractor(BaseFeatureExtractor):
    """
    Improved deep feature extractor with batch processing and GPU acceleration.
    
    Features:
    - Multiple pre-trained CNN architectures (EfficientNet, ResNet, VGG, etc.)
    - Batch processing for memory efficiency
    - GPU acceleration with automatic CPU fallback
    - Multi-layer feature extraction
    - Feature validation and normalization
    - Comprehensive error handling and recovery
    - Memory usage monitoring
    - Progress tracking and statistics
    """
    
    SUPPORTED_MODELS = {
        'efficientnet_b0': models.efficientnet_b0,
        'efficientnet_b4': models.efficientnet_b4,
        'efficientnet_b7': models.efficientnet_b7,
        'resnet50': models.resnet50,
        'resnet101': models.resnet101,
        'vgg16': models.vgg16,
        'vgg19': models.vgg19,
        'densenet121': models.densenet121,
        'mobilenet_v3_large': models.mobilenet_v3_large,
    }
    
    def __init__(self, config: Optional[DeepFeatureConfig] = None):
        """
        Initialize DeepFeatureExtractor with configuration.
        
        Args:
            config: DeepFeatureConfig object with extraction parameters
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for deep feature extraction")
        
        self.config = config or DeepFeatureConfig()
        self.model = None
        self.device = None
        self.transform = None
        self.feature_hooks = {}
        self.cached_features = {}
        
        # Initialize device
        self._setup_device()
        
        # Setup image transforms
        self._setup_transforms()
        
        logger.info(f"DeepFeatureExtractor initialized: model={self.config.model_name}, "
                   f"device={self.device}, batch_size={self.config.batch_size}")
    
    def _setup_device(self):
        """Setup computation device (GPU/CPU)."""
        if self.config.device == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
                logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
            else:
                self.device = torch.device('cpu')
                logger.info("GPU not available, using CPU")
        else:
            self.device = torch.device(self.config.device)
            logger.info(f"Using specified device: {self.device}")
    
    def _setup_transforms(self):
        """Setup image preprocessing transforms."""
        self.transform = transforms.Compose([
            transforms.Resize(self.config.input_size),
            transforms.CenterCrop(self.config.input_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet means
                std=[0.229, 0.224, 0.225]   # ImageNet stds
            )
        ])
    
    def load_model(self, model_name: Optional[str] = None) -> bool:
        """
        Load and prepare the CNN model.
        
        Args:
            model_name: Name of the model to load (uses config if None)
            
        Returns:
            True if model loaded successfully, False otherwise
        """
        start_time = time.time()
        
        try:
            model_name = model_name or self.config.model_name
            
            if model_name not in self.SUPPORTED_MODELS:
                raise ValueError(f"Unsupported model: {model_name}. "
                               f"Supported models: {list(self.SUPPORTED_MODELS.keys())}")
            
            logger.info(f"Loading model: {model_name}")
            
            # Load pre-trained model
            model_class = self.SUPPORTED_MODELS[model_name]
            self.model = model_class(pretrained=self.config.use_pretrained)
            
            # Move to device
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Setup feature extraction hooks
            self._setup_feature_hooks()
            
            load_time = time.time() - start_time
            logger.info(f"Model loaded successfully in {load_time:.2f}s")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            return False
    
    def _setup_feature_hooks(self):
        """Setup hooks to extract features from intermediate layers."""
        self.feature_hooks = {}
        
        def get_activation(name):
            def hook(model, input, output):
                # Store flattened features
                if isinstance(output, torch.Tensor):
                    # Flatten spatial dimensions but keep batch dimension
                    features = output.view(output.size(0), -1)
                    self.feature_hooks[name] = features.detach()
            return hook
        
        # Register hooks for specified layers
        for layer_name in self.config.feature_layers:
            try:
                layer = self._get_layer_by_name(layer_name)
                if layer is not None:
                    layer.register_forward_hook(get_activation(layer_name))
                    logger.debug(f"Registered hook for layer: {layer_name}")
            except Exception as e:
                logger.warning(f"Could not register hook for layer {layer_name}: {e}")
    
    def _get_layer_by_name(self, layer_name: str):
        """Get model layer by name."""
        try:
            # Handle nested layer names (e.g., 'features.5')
            layer = self.model
            for part in layer_name.split('.'):
                if part.isdigit():
                    layer = layer[int(part)]
                else:
                    layer = getattr(layer, part)
            return layer
        except (AttributeError, IndexError, KeyError):
            logger.warning(f"Layer {layer_name} not found in model")
            return None
    
    def extract_features(self, image_path: Union[str, Path]) -> FeatureResult:
        """
        Extract features from a single image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            FeatureResult with extracted features
        """
        start_time = time.time()
        image_path = Path(image_path)
        
        result = FeatureResult(input_path=image_path)
        
        try:
            # Ensure model is loaded
            if self.model is None:
                if not self.load_model():
                    result.error_message = "Failed to load model"
                    return result
            
            # Load and preprocess image
            try:
                image = Image.open(image_path).convert('RGB')
                input_tensor = self.transform(image).unsqueeze(0).to(self.device)
            except Exception as e:
                result.error_message = f"Failed to load image: {str(e)}"
                return result
            
            # Extract features
            with torch.no_grad():
                # Clear previous hooks
                self.feature_hooks.clear()
                
                # Forward pass
                _ = self.model(input_tensor)
                
                # Collect features from hooks
                all_features = []
                feature_names = []
                
                for layer_name in self.config.feature_layers:
                    if layer_name in self.feature_hooks:
                        layer_features = self.feature_hooks[layer_name].cpu().numpy()
                        # Take first batch element
                        layer_features = layer_features[0]
                        
                        # Limit feature dimensions if specified
                        if (self.config.feature_dim_limit > 0 and 
                            len(layer_features) > self.config.feature_dim_limit):
                            layer_features = layer_features[:self.config.feature_dim_limit]
                        
                        all_features.append(layer_features)
                        feature_names.extend([f"{layer_name}_{i}" for i in range(len(layer_features))])
                
                if all_features:
                    # Concatenate features from all layers
                    features = np.concatenate(all_features)
                    
                    # Normalize features if requested
                    if self.config.normalize_features:
                        features = self._normalize_features(features)
                    
                    # Validate features
                    if self._validate_features(features):
                        result.features = features
                        result.feature_names = feature_names
                    else:
                        result.error_message = "Feature validation failed"
                else:
                    result.error_message = "No features extracted"
            
        except Exception as e:
            result.error_message = f"Feature extraction failed: {str(e)}"
            logger.error(f"Error extracting features from {image_path}: {e}", exc_info=True)
        
        finally:
            result.processing_time = time.time() - start_time
        
        return result
    
    def batch_extract(self, 
                     image_paths: List[Union[str, Path]], 
                     show_progress: bool = True) -> Tuple[List[FeatureResult], DeepFeatureStats]:
        """
        Extract features from multiple images using batch processing.
        
        Args:
            image_paths: List of paths to image files
            show_progress: Whether to show progress updates
            
        Returns:
            Tuple of (feature results list, extraction statistics)
        """
        start_time = time.time()
        image_paths = [Path(p) for p in image_paths]
        
        logger.info(f"Starting batch feature extraction for {len(image_paths)} images")
        
        # Initialize statistics
        stats = DeepFeatureStats(
            total_images=len(image_paths),
            gpu_used=self.device.type == 'cuda'
        )
        
        # Ensure model is loaded
        if self.model is None:
            model_load_start = time.time()
            if not self.load_model():
                # Return failed results for all images
                failed_results = []
                for path in image_paths:
                    result = FeatureResult(input_path=path, error_message="Failed to load model")
                    failed_results.append(result)
                stats.failed_extractions = len(image_paths)
                return failed_results, stats
            stats.model_load_time = time.time() - model_load_start
        
        # Create dataset and dataloader
        dataset = ImageDataset(image_paths, self.transform)
        dataloader = DataLoader(
            dataset, 
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == 'cuda'
        )
        
        results = []
        batch_times = []
        
        try:
            with torch.no_grad():
                for batch_idx, (images, paths) in enumerate(dataloader):
                    batch_start = time.time()
                    
                    # Skip None images (failed to load)
                    valid_indices = [i for i, img in enumerate(images) if img is not None]
                    
                    if not valid_indices:
                        # All images in batch failed to load
                        for path in paths:
                            result = FeatureResult(
                                input_path=Path(path),
                                error_message="Failed to load image"
                            )
                            results.append(result)
                            stats.failed_extractions += 1
                        continue
                    
                    # Filter valid images and paths
                    valid_images = torch.stack([images[i] for i in valid_indices])
                    valid_paths = [paths[i] for i in valid_indices]
                    
                    # Move to device
                    valid_images = valid_images.to(self.device)
                    
                    try:
                        # Clear previous hooks
                        self.feature_hooks.clear()
                        
                        # Forward pass
                        _ = self.model(valid_images)
                        
                        # Process each image in the batch
                        for img_idx, path in enumerate(valid_paths):
                            result = FeatureResult(input_path=Path(path))
                            
                            try:
                                # Collect features for this image
                                all_features = []
                                feature_names = []
                                
                                for layer_name in self.config.feature_layers:
                                    if layer_name in self.feature_hooks:
                                        layer_features = self.feature_hooks[layer_name][img_idx].cpu().numpy()
                                        
                                        # Limit feature dimensions
                                        if (self.config.feature_dim_limit > 0 and 
                                            len(layer_features) > self.config.feature_dim_limit):
                                            layer_features = layer_features[:self.config.feature_dim_limit]
                                        
                                        all_features.append(layer_features)
                                        feature_names.extend([f"{layer_name}_{i}" for i in range(len(layer_features))])
                                
                                if all_features:
                                    # Concatenate and process features
                                    features = np.concatenate(all_features)
                                    
                                    if self.config.normalize_features:
                                        features = self._normalize_features(features)
                                    
                                    if self._validate_features(features):
                                        result.features = features
                                        result.feature_names = feature_names
                                        stats.successful_extractions += 1
                                        
                                        # Update feature dimensions (first successful extraction)
                                        if stats.feature_dimensions == 0:
                                            stats.feature_dimensions = len(features)
                                    else:
                                        result.error_message = "Feature validation failed"
                                        stats.failed_extractions += 1
                                else:
                                    result.error_message = "No features extracted"
                                    stats.failed_extractions += 1
                                    
                            except Exception as e:
                                result.error_message = f"Feature processing failed: {str(e)}"
                                stats.failed_extractions += 1
                                error_type = type(e).__name__
                                stats.error_distribution[error_type] = stats.error_distribution.get(error_type, 0) + 1
                            
                            results.append(result)
                    
                    except Exception as e:
                        # Batch processing failed, create error results
                        for path in valid_paths:
                            result = FeatureResult(
                                input_path=Path(path),
                                error_message=f"Batch processing failed: {str(e)}"
                            )
                            results.append(result)
                            stats.failed_extractions += 1
                        
                        error_type = type(e).__name__
                        stats.error_distribution[error_type] = stats.error_distribution.get(error_type, 0) + 1
                    
                    # Add failed results for invalid images
                    invalid_indices = [i for i in range(len(images)) if i not in valid_indices]
                    for i in invalid_indices:
                        result = FeatureResult(
                            input_path=Path(paths[i]),
                            error_message="Failed to load image"
                        )
                        results.append(result)
                        stats.failed_extractions += 1
                    
                    batch_time = time.time() - batch_start
                    batch_times.append(batch_time)
                    
                    if show_progress and (batch_idx + 1) % 10 == 0:
                        processed = min((batch_idx + 1) * self.config.batch_size, len(image_paths))
                        logger.info(f"Processed {processed}/{len(image_paths)} images "
                                   f"({processed/len(image_paths)*100:.1f}%)")
        
        except Exception as e:
            logger.error(f"Batch extraction failed: {e}", exc_info=True)
            # Create error results for remaining images
            remaining_count = len(image_paths) - len(results)
            for i in range(remaining_count):
                result = FeatureResult(
                    input_path=image_paths[len(results) + i],
                    error_message=f"Batch extraction failed: {str(e)}"
                )
                results.append(result)
                stats.failed_extractions += 1
        
        # Finalize statistics
        stats.total_processing_time = time.time() - start_time
        if batch_times:
            stats.average_batch_time = np.mean(batch_times)
        
        # Monitor memory usage if on GPU
        if self.device.type == 'cuda':
            stats.memory_peak_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
            torch.cuda.reset_peak_memory_stats()
        
        logger.info(f"Batch extraction completed: {stats.successful_extractions}/{stats.total_images} successful "
                   f"({stats.success_rate:.1f}%) in {stats.total_processing_time:.2f}s")
        
        return results, stats    

    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """
        Normalize features using L2 normalization.
        
        Args:
            features: Feature array to normalize
            
        Returns:
            Normalized feature array
        """
        try:
            # L2 normalization
            norm = np.linalg.norm(features)
            if norm > 0:
                return features / norm
            else:
                return features
        except Exception as e:
            logger.warning(f"Feature normalization failed: {e}")
            return features
    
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
                logger.warning("Features contain NaN or infinite values")
                return False
            
            # Check if features are all zeros
            if np.all(features == 0):
                logger.warning("Features are all zeros")
                return False
            
            # Check feature dimensionality
            if len(features) == 0:
                logger.warning("Empty feature vector")
                return False
            
            # Check for reasonable variance
            if np.var(features) < 1e-10:
                logger.warning("Features have very low variance")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Feature validation error: {e}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        if self.model is None:
            return {'model_loaded': False}
        
        try:
            # Count parameters
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            
            return {
                'model_loaded': True,
                'model_name': self.config.model_name,
                'device': str(self.device),
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'input_size': self.config.input_size,
                'feature_layers': self.config.feature_layers,
                'batch_size': self.config.batch_size
            }
        except Exception as e:
            logger.error(f"Error getting model info: {e}")
            return {'model_loaded': True, 'error': str(e)}
    
    def generate_extraction_report(self, 
                                 stats: DeepFeatureStats, 
                                 output_path: Optional[Path] = None) -> Dict:
        """
        Generate comprehensive feature extraction report.
        
        Args:
            stats: DeepFeatureStats from extraction operation
            output_path: Optional path to save report as JSON
            
        Returns:
            Dictionary containing the extraction report
        """
        model_info = self.get_model_info()
        
        report = {
            'summary': {
                'total_images': stats.total_images,
                'successful_extractions': stats.successful_extractions,
                'failed_extractions': stats.failed_extractions,
                'success_rate': f"{stats.success_rate:.2f}%",
                'total_processing_time': f"{stats.total_processing_time:.2f}s",
                'average_time_per_image': f"{stats.average_time_per_image:.4f}s",
                'average_batch_time': f"{stats.average_batch_time:.4f}s"
            },
            'model_information': model_info,
            'feature_statistics': {
                'feature_dimensions': stats.feature_dimensions,
                'normalize_features': self.config.normalize_features,
                'feature_dim_limit': self.config.feature_dim_limit
            },
            'performance_metrics': {
                'model_load_time': f"{stats.model_load_time:.2f}s",
                'gpu_used': stats.gpu_used,
                'memory_peak_mb': f"{stats.memory_peak_mb:.2f}MB" if stats.gpu_used else "N/A",
                'batch_size': self.config.batch_size,
                'num_workers': self.config.num_workers
            },
            'error_analysis': {
                'error_distribution': dict(stats.error_distribution),
                'total_errors': sum(stats.error_distribution.values())
            },
            'configuration': {
                'model_name': self.config.model_name,
                'feature_layers': self.config.feature_layers,
                'input_size': self.config.input_size,
                'batch_size': self.config.batch_size,
                'device': str(self.device),
                'normalize_features': self.config.normalize_features,
                'use_pretrained': self.config.use_pretrained
            }
        }
        
        if output_path:
            import json
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Extraction report saved to {output_path}")
        
        return report
    
    def clear_cache(self):
        """Clear cached features and free GPU memory."""
        self.cached_features.clear()
        
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            logger.info("GPU cache cleared")
    
    def __del__(self):
        """Cleanup when object is destroyed."""
        try:
            self.clear_cache()
        except:
            pass


def extract_deep_features_from_directory(directory_path: Union[str, Path],
                                       output_path: Union[str, Path],
                                       config: Optional[DeepFeatureConfig] = None,
                                       save_format: str = 'npz') -> Tuple[List[FeatureResult], DeepFeatureStats]:
    """
    Convenience function to extract deep features from all images in a directory.
    
    Args:
        directory_path: Path to directory containing images
        output_path: Path to save extracted features
        config: Optional DeepFeatureConfig for customization
        save_format: Format to save features ('npz', 'csv', 'json')
        
    Returns:
        Tuple of (feature results, extraction statistics)
    """
    directory_path = Path(directory_path)
    output_path = Path(output_path)
    
    # Create extractor
    extractor = DeepFeatureExtractor(config)
    
    # Find all image files
    image_paths = []
    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']:
        image_paths.extend(directory_path.rglob(f'*{ext}'))
    
    logger.info(f"Found {len(image_paths)} images in {directory_path}")
    
    if not image_paths:
        logger.warning("No images found in directory")
        return [], DeepFeatureStats()
    
    # Extract features
    results, stats = extractor.batch_extract(image_paths)
    
    # Save features
    if save_format and output_path:
        _save_features(results, output_path, save_format)
    
    return results, stats


def _save_features(results: List[FeatureResult], 
                  output_path: Path, 
                  save_format: str):
    """
    Save extracted features to file.
    
    Args:
        results: List of FeatureResult objects
        output_path: Path to save features
        save_format: Format to save ('npz', 'csv', 'json')
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Filter successful results
    successful_results = [r for r in results if r.success and r.features is not None]
    
    if not successful_results:
        logger.warning("No successful feature extractions to save")
        return
    
    try:
        if save_format == 'npz':
            # Save as NumPy compressed format
            features_dict = {}
            for i, result in enumerate(successful_results):
                key = f"features_{i}"
                features_dict[key] = result.features
                features_dict[f"path_{i}"] = str(result.input_path)
            
            np.savez_compressed(output_path.with_suffix('.npz'), **features_dict)
            
        elif save_format == 'csv':
            # Save as CSV
            import pandas as pd
            
            # Create DataFrame
            data = []
            for result in successful_results:
                row = {'image_path': str(result.input_path)}
                for i, feature_val in enumerate(result.features):
                    row[f'feature_{i}'] = feature_val
                data.append(row)
            
            df = pd.DataFrame(data)
            df.to_csv(output_path.with_suffix('.csv'), index=False)
            
        elif save_format == 'json':
            # Save as JSON
            import json
            
            data = []
            for result in successful_results:
                data.append({
                    'image_path': str(result.input_path),
                    'features': result.features.tolist(),
                    'feature_names': result.feature_names,
                    'processing_time': result.processing_time
                })
            
            with open(output_path.with_suffix('.json'), 'w') as f:
                json.dump(data, f, indent=2)
        
        logger.info(f"Features saved to {output_path} in {save_format} format")
        
    except Exception as e:
        logger.error(f"Error saving features: {e}")


# Model factory function
def create_deep_feature_extractor(model_name: str = 'efficientnet_b4',
                                 batch_size: int = 16,
                                 device: str = 'auto',
                                 **kwargs) -> DeepFeatureExtractor:
    """
    Factory function to create a DeepFeatureExtractor with common configurations.
    
    Args:
        model_name: Name of the CNN model to use
        batch_size: Batch size for processing
        device: Device to use ('auto', 'cuda', 'cpu')
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured DeepFeatureExtractor instance
    """
    config = DeepFeatureConfig(
        model_name=model_name,
        batch_size=batch_size,
        device=device,
        **kwargs
    )
    
    return DeepFeatureExtractor(config)