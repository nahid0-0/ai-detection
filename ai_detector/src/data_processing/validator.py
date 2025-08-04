"""Image validation module for AI detection pipeline."""

import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
from dataclasses import dataclass, field
import time

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageFile
except ImportError as e:
    print(f"Missing dependency: {e}")
    raise

# Optional import for magic
try:
    import magic
    HAS_MAGIC = True
except ImportError:
    HAS_MAGIC = False

from ..core.base_classes import ProcessingResult

ImageFile.LOAD_TRUNCATED_IMAGES = True
logger = logging.getLogger(__name__)

@dataclass
class ValidationResult(ProcessingResult):
    """Result of image validation operation."""
    is_valid: bool = False
    validation_errors: List[str] = field(default_factory=list)
    file_size_mb: float = 0.0
    dimensions: Optional[Tuple[int, int]] = None
    format: Optional[str] = None
    
    def __post_init__(self):
        self.success = self.is_valid

@dataclass 
class ValidationStats:
    """Statistics from batch validation operations."""
    total_images: int = 0
    valid_images: int = 0
    invalid_images: int = 0
    processing_time: float = 0.0
    
    @property
    def success_rate(self) -> float:
        return (self.valid_images / self.total_images * 100) if self.total_images > 0 else 0.0

class ImageValidator:
    """Comprehensive image validator."""
    
    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    
    def __init__(self, min_width: int = 32, min_height: int = 32, 
                 max_width: int = 8192, max_height: int = 8192,
                 max_file_size_mb: float = 50.0):
        self.min_width = min_width
        self.min_height = min_height
        self.max_width = max_width
        self.max_height = max_height
        self.max_file_size_mb = max_file_size_mb
        
        logger.info(f"ImageValidator initialized")
    
    def validate_image(self, image_path: Union[str, Path]) -> ValidationResult:
        """Validate a single image file."""
        start_time = time.time()
        image_path = Path(image_path)
        
        result = ValidationResult(input_path=image_path)
        
        try:
            if not image_path.exists():
                result.validation_errors.append("File does not exist")
                return result
            
            # Check file size
            file_size_bytes = image_path.stat().st_size
            file_size_mb = file_size_bytes / (1024 * 1024)
            result.file_size_mb = file_size_mb
            
            if file_size_mb > self.max_file_size_mb:
                result.validation_errors.append(f"File too large: {file_size_mb:.2f}MB")
            
            # Check extension
            file_extension = image_path.suffix.lower()
            if file_extension not in self.SUPPORTED_FORMATS:
                result.validation_errors.append(f"Unsupported format: {file_extension}")
                return result
            
            # Try to load image
            try:
                with Image.open(image_path) as img:
                    result.dimensions = (img.width, img.height)
                    result.format = img.format
                    
                    width, height = result.dimensions
                    if width < self.min_width or height < self.min_height:
                        result.validation_errors.append(f"Image too small: {width}x{height}")
                    
                    if width > self.max_width or height > self.max_height:
                        result.validation_errors.append(f"Image too large: {width}x{height}")
                    
                    img.load()  # Test if image can be fully loaded
                    
            except Exception as e:
                result.validation_errors.append(f"Cannot load image: {str(e)}")
            
            result.is_valid = len(result.validation_errors) == 0
            
        except Exception as e:
            result.validation_errors.append(f"Validation error: {str(e)}")
            logger.error(f"Error validating {image_path}: {e}")
        
        finally:
            result.processing_time = time.time() - start_time
        
        return result
    
    def batch_validate(self, image_paths: List[Union[str, Path]]) -> Tuple[List[ValidationResult], ValidationStats]:
        """Validate multiple images."""
        start_time = time.time()
        
        results = []
        stats = ValidationStats(total_images=len(image_paths))
        
        for path in image_paths:
            result = self.validate_image(path)
            results.append(result)
            
            if result.is_valid:
                stats.valid_images += 1
            else:
                stats.invalid_images += 1
        
        stats.processing_time = time.time() - start_time
        
        logger.info(f"Validated {len(image_paths)} images: {stats.valid_images} valid, "
                   f"{stats.invalid_images} invalid ({stats.success_rate:.1f}% success)")
        
        return results, stats

def validate_image_directory(directory_path: Union[str, Path], 
                           validator: Optional[ImageValidator] = None) -> Tuple[List[ValidationResult], ValidationStats]:
    """Validate all images in a directory."""
    directory_path = Path(directory_path)
    
    if validator is None:
        validator = ImageValidator()
    
    image_paths = []
    for ext in validator.SUPPORTED_FORMATS:
        image_paths.extend(directory_path.rglob(f'*{ext}'))
    
    return validator.batch_validate(image_paths)