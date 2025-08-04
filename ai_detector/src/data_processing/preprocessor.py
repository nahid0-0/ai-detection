"""
Image preprocessing module for AI detection pipeline.

This module provides robust image preprocessing capabilities including
standardization, resizing, aspect ratio preservation, and batch processing
with comprehensive error handling.
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Literal
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import shutil

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageOps, ImageFile
except ImportError as e:
    print(f"Missing required dependency: {e}")
    print("Please install: pip install opencv-python pillow")
    raise

from ..core.base_classes import ProcessingResult
from ..core.exceptions import ImageValidationError
from ..utils.logging_utils import get_logger

# Allow loading of truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True

logger = get_logger(__name__)


@dataclass
class PreprocessingResult(ProcessingResult):
    """Result of image preprocessing operation."""
    original_size: Optional[Tuple[int, int]] = None
    processed_size: Optional[Tuple[int, int]] = None
    output_path: Optional[Path] = None
    preprocessing_applied: List[str] = field(default_factory=list)
    file_size_reduction: float = 0.0  # Percentage reduction in file size
    
    def __post_init__(self):
        """Set success based on whether output was created."""
        self.success = self.output_path is not None and self.output_path.exists()


@dataclass
class PreprocessingStats:
    """Statistics from batch preprocessing operations."""
    total_images: int = 0
    successful_images: int = 0
    failed_images: int = 0
    skipped_images: int = 0
    total_processing_time: float = 0.0
    total_original_size_mb: float = 0.0
    total_processed_size_mb: float = 0.0
    average_size_reduction: float = 0.0
    error_distribution: Dict[str, int] = field(default_factory=dict)
    
    @property
    def success_rate(self) -> float:
        """Calculate preprocessing success rate."""
        return (self.successful_images / self.total_images * 100) if self.total_images > 0 else 0.0
    
    @property
    def total_size_reduction(self) -> float:
        """Calculate total size reduction percentage."""
        if self.total_original_size_mb > 0:
            return ((self.total_original_size_mb - self.total_processed_size_mb) / 
                   self.total_original_size_mb * 100)
        return 0.0


class ImagePreprocessor:
    """
    Robust image preprocessor with comprehensive error handling and optimization.
    
    Features:
    - Standardized image resizing to target dimensions
    - Aspect ratio preservation with smart cropping/padding
    - Multiple resize strategies (crop, pad, stretch)
    - Format conversion and optimization
    - Batch processing with parallel execution
    - Memory-efficient processing for large datasets
    - Comprehensive error handling and recovery
    - Progress tracking and statistics
    """
    
    SUPPORTED_INPUT_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    SUPPORTED_OUTPUT_FORMATS = {'JPEG', 'PNG', 'BMP', 'TIFF', 'WEBP'}
    
    def __init__(self,
                 target_size: Tuple[int, int] = (512, 512),
                 resize_strategy: Literal['crop', 'pad', 'stretch'] = 'crop',
                 output_format: str = 'JPEG',
                 output_quality: int = 95,
                 maintain_aspect_ratio: bool = True,
                 background_color: Tuple[int, int, int] = (0, 0, 0),
                 num_workers: int = 4,
                 batch_size: int = 32,
                 memory_limit_gb: float = 8.0):
        """
        Initialize ImagePreprocessor with processing parameters.
        
        Args:
            target_size: Target dimensions (width, height) for processed images
            resize_strategy: How to handle aspect ratio ('crop', 'pad', 'stretch')
            output_format: Output image format (JPEG, PNG, etc.)
            output_quality: Quality for lossy formats (1-100)
            maintain_aspect_ratio: Whether to preserve original aspect ratio
            background_color: Background color for padding (RGB)
            num_workers: Number of worker threads for parallel processing
            batch_size: Number of images to process in each batch
            memory_limit_gb: Memory limit for batch processing
        """
        self.target_size = target_size
        self.resize_strategy = resize_strategy
        self.output_format = output_format.upper()
        self.output_quality = max(1, min(100, output_quality))
        self.maintain_aspect_ratio = maintain_aspect_ratio
        self.background_color = background_color
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.memory_limit_gb = memory_limit_gb
        
        # Validate parameters
        if self.output_format not in self.SUPPORTED_OUTPUT_FORMATS:
            raise ValueError(f"Unsupported output format: {output_format}")
        
        if resize_strategy not in ['crop', 'pad', 'stretch']:
            raise ValueError(f"Invalid resize strategy: {resize_strategy}")
        
        logger.info(f"ImagePreprocessor initialized: target_size={target_size}, "
                   f"strategy={resize_strategy}, format={output_format}, "
                   f"quality={output_quality}")
    
    def preprocess_image(self, 
                        input_path: Union[str, Path], 
                        output_path: Union[str, Path],
                        overwrite: bool = False) -> PreprocessingResult:
        """
        Preprocess a single image file.
        
        Args:
            input_path: Path to input image
            output_path: Path for output image
            overwrite: Whether to overwrite existing output files
            
        Returns:
            PreprocessingResult with processing details
        """
        start_time = time.time()
        input_path = Path(input_path)
        output_path = Path(output_path)
        
        result = PreprocessingResult(
            input_path=input_path,
            processing_time=0.0
        )
        
        try:
            # Check if input exists
            if not input_path.exists():
                result.error_message = "Input file does not exist"
                return result
            
            # Check if output already exists
            if output_path.exists() and not overwrite:
                result.error_message = "Output file already exists"
                result.output_path = output_path
                return result
            
            # Create output directory if needed
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Get original file size
            original_size_bytes = input_path.stat().st_size
            
            # Load and validate image
            image, original_size = self._load_image(input_path)
            if image is None:
                result.error_message = "Could not load input image"
                return result
            
            result.original_size = original_size
            
            # Apply preprocessing steps
            processed_image = self._apply_preprocessing(image, result)
            
            if processed_image is None:
                result.error_message = "Preprocessing failed"
                return result
            
            # Save processed image
            success = self._save_image(processed_image, output_path, result)
            
            if success:
                result.output_path = output_path
                result.processed_size = self.target_size
                
                # Calculate file size reduction
                if output_path.exists():
                    processed_size_bytes = output_path.stat().st_size
                    if original_size_bytes > 0:
                        result.file_size_reduction = (
                            (original_size_bytes - processed_size_bytes) / 
                            original_size_bytes * 100
                        )
            
        except Exception as e:
            result.error_message = f"Preprocessing error: {str(e)}"
            logger.error(f"Error preprocessing {input_path}: {e}", exc_info=True)
        
        finally:
            result.processing_time = time.time() - start_time
        
        return result
    
    def _load_image(self, image_path: Path) -> Tuple[Optional[Image.Image], Optional[Tuple[int, int]]]:
        """
        Load image using PIL with fallback to OpenCV.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (PIL Image object, original size) or (None, None) if failed
        """
        try:
            # Try PIL first
            with Image.open(image_path) as img:
                # Convert to RGB if necessary
                if img.mode in ('RGBA', 'LA', 'P'):
                    # Handle transparency by compositing with background
                    background = Image.new('RGB', img.size, self.background_color)
                    if img.mode == 'P':
                        img = img.convert('RGBA')
                    background.paste(img, mask=img.split()[-1] if img.mode in ('RGBA', 'LA') else None)
                    img = background
                elif img.mode != 'RGB':
                    img = img.convert('RGB')
                
                original_size = img.size
                # Create a copy to avoid issues with file handles
                img_copy = img.copy()
                
                return img_copy, original_size
                
        except Exception as pil_error:
            logger.debug(f"PIL failed to load {image_path}: {pil_error}")
            
            # Try OpenCV as fallback
            try:
                img_array = cv2.imread(str(image_path))
                if img_array is not None:
                    # Convert BGR to RGB
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
                    height, width = img_array.shape[:2]
                    original_size = (width, height)
                    
                    # Convert to PIL Image
                    pil_image = Image.fromarray(img_array)
                    return pil_image, original_size
                    
            except Exception as cv_error:
                logger.debug(f"OpenCV failed to load {image_path}: {cv_error}")
        
        return None, None
    
    def _apply_preprocessing(self, image: Image.Image, result: PreprocessingResult) -> Optional[Image.Image]:
        """
        Apply preprocessing steps to the image.
        
        Args:
            image: PIL Image object
            result: PreprocessingResult to track applied operations
            
        Returns:
            Processed PIL Image or None if failed
        """
        try:
            processed_image = image.copy()
            
            # Apply resizing based on strategy
            if self.resize_strategy == 'stretch':
                processed_image = self._resize_stretch(processed_image)
                result.preprocessing_applied.append('stretch_resize')
                
            elif self.resize_strategy == 'crop':
                processed_image = self._resize_crop(processed_image)
                result.preprocessing_applied.append('crop_resize')
                
            elif self.resize_strategy == 'pad':
                processed_image = self._resize_pad(processed_image)
                result.preprocessing_applied.append('pad_resize')
            
            # Apply any additional preprocessing
            processed_image = self._apply_enhancements(processed_image, result)
            
            return processed_image
            
        except Exception as e:
            logger.error(f"Error applying preprocessing: {e}")
            return None
    
    def _resize_stretch(self, image: Image.Image) -> Image.Image:
        """Resize image by stretching to target dimensions."""
        return image.resize(self.target_size, Image.Resampling.LANCZOS)
    
    def _resize_crop(self, image: Image.Image) -> Image.Image:
        """Resize image by cropping to maintain aspect ratio."""
        # Calculate scaling factor to fit the larger dimension
        width, height = image.size
        target_width, target_height = self.target_size
        
        scale_w = target_width / width
        scale_h = target_height / height
        scale = max(scale_w, scale_h)  # Scale to fit larger dimension
        
        # Resize image
        new_width = int(width * scale)
        new_height = int(height * scale)
        resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Crop to target size from center
        left = (new_width - target_width) // 2
        top = (new_height - target_height) // 2
        right = left + target_width
        bottom = top + target_height
        
        return resized.crop((left, top, right, bottom))
    
    def _resize_pad(self, image: Image.Image) -> Image.Image:
        """Resize image by padding to maintain aspect ratio."""
        # Calculate scaling factor to fit the smaller dimension
        width, height = image.size
        target_width, target_height = self.target_size
        
        scale_w = target_width / width
        scale_h = target_height / height
        scale = min(scale_w, scale_h)  # Scale to fit smaller dimension
        
        # Resize image
        new_width = int(width * scale)
        new_height = int(height * scale)
        resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Create background with target size
        background = Image.new('RGB', self.target_size, self.background_color)
        
        # Paste resized image in center
        paste_x = (target_width - new_width) // 2
        paste_y = (target_height - new_height) // 2
        background.paste(resized, (paste_x, paste_y))
        
        return background
    
    def _apply_enhancements(self, image: Image.Image, result: PreprocessingResult) -> Image.Image:
        """
        Apply additional image enhancements.
        
        Args:
            image: PIL Image object
            result: PreprocessingResult to track applied operations
            
        Returns:
            Enhanced PIL Image
        """
        try:
            # Auto-orient based on EXIF data
            image = ImageOps.exif_transpose(image)
            result.preprocessing_applied.append('exif_transpose')
            
            # Additional enhancements can be added here
            # e.g., brightness/contrast adjustment, noise reduction, etc.
            
            return image
            
        except Exception as e:
            logger.debug(f"Error applying enhancements: {e}")
            return image
    
    def _save_image(self, image: Image.Image, output_path: Path, result: PreprocessingResult) -> bool:
        """
        Save processed image to file.
        
        Args:
            image: PIL Image object to save
            output_path: Output file path
            result: PreprocessingResult to track operations
            
        Returns:
            True if successful, False otherwise
        """
        try:
            save_kwargs = {}
            
            if self.output_format == 'JPEG':
                save_kwargs.update({
                    'format': 'JPEG',
                    'quality': self.output_quality,
                    'optimize': True
                })
                # Ensure RGB mode for JPEG
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                    
            elif self.output_format == 'PNG':
                save_kwargs.update({
                    'format': 'PNG',
                    'optimize': True
                })
                
            elif self.output_format == 'WEBP':
                save_kwargs.update({
                    'format': 'WEBP',
                    'quality': self.output_quality,
                    'optimize': True
                })
                
            else:
                save_kwargs['format'] = self.output_format
            
            # Save image
            image.save(output_path, **save_kwargs)
            result.preprocessing_applied.append(f'save_{self.output_format.lower()}')
            
            return True
            
        except Exception as e:
            logger.error(f"Error saving image to {output_path}: {e}")
            return False    
 
   def batch_preprocess(self, 
                        image_list: List[Tuple[Path, Path]], 
                        overwrite: bool = False,
                        show_progress: bool = True) -> Tuple[List[PreprocessingResult], PreprocessingStats]:
        """
        Preprocess multiple images in parallel batches.
        
        Args:
            image_list: List of (input_path, output_path) tuples
            overwrite: Whether to overwrite existing output files
            show_progress: Whether to show progress updates
            
        Returns:
            Tuple of (preprocessing results list, preprocessing statistics)
        """
        start_time = time.time()
        
        logger.info(f"Starting batch preprocessing of {len(image_list)} images "
                   f"with {self.num_workers} workers")
        
        results = []
        stats = PreprocessingStats(total_images=len(image_list))
        
        # Process images in parallel batches
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            # Submit all tasks
            future_to_paths = {
                executor.submit(self.preprocess_image, input_path, output_path, overwrite): (input_path, output_path)
                for input_path, output_path in image_list
            }
            
            # Collect results
            completed = 0
            for future in as_completed(future_to_paths):
                input_path, output_path = future_to_paths[future]
                
                try:
                    result = future.result()
                    results.append(result)
                    
                    # Update statistics
                    self._update_stats(stats, result)
                    
                except Exception as e:
                    # Create error result for failed task
                    error_result = PreprocessingResult(
                        input_path=input_path,
                        error_message=f"Task execution failed: {str(e)}",
                        processing_time=0.0
                    )
                    results.append(error_result)
                    stats.failed_images += 1
                    
                    error_type = type(e).__name__
                    stats.error_distribution[error_type] = stats.error_distribution.get(error_type, 0) + 1
                    
                    logger.error(f"Task failed for {input_path}: {e}")
                
                completed += 1
                if show_progress and completed % 50 == 0:
                    logger.info(f"Processed {completed}/{len(image_list)} images "
                               f"({completed/len(image_list)*100:.1f}%)")
        
        # Finalize statistics
        stats.total_processing_time = time.time() - start_time
        
        # Calculate average size reduction
        if stats.successful_images > 0:
            total_reduction = sum(r.file_size_reduction for r in results if r.success and r.file_size_reduction > 0)
            stats.average_size_reduction = total_reduction / stats.successful_images
        
        logger.info(f"Batch preprocessing completed: {stats.successful_images}/{stats.total_images} successful "
                   f"({stats.success_rate:.1f}%) in {stats.total_processing_time:.2f}s")
        
        return results, stats
    
    def _update_stats(self, stats: PreprocessingStats, result: PreprocessingResult) -> None:
        """Update preprocessing statistics with a single result."""
        if result.success:
            stats.successful_images += 1
            
            # Update file size statistics
            if result.input_path and result.input_path.exists():
                original_size_mb = result.input_path.stat().st_size / (1024 * 1024)
                stats.total_original_size_mb += original_size_mb
            
            if result.output_path and result.output_path.exists():
                processed_size_mb = result.output_path.stat().st_size / (1024 * 1024)
                stats.total_processed_size_mb += processed_size_mb
        
        elif result.error_message:
            if "already exists" in result.error_message:
                stats.skipped_images += 1
            else:
                stats.failed_images += 1
                
                # Track error distribution
                if ":" in result.error_message:
                    error_type = result.error_message.split(':')[0].strip()
                else:
                    error_type = result.error_message
                
                stats.error_distribution[error_type] = stats.error_distribution.get(error_type, 0) + 1
    
    def preprocess_directory(self,
                           input_dir: Union[str, Path],
                           output_dir: Union[str, Path],
                           recursive: bool = True,
                           overwrite: bool = False,
                           preserve_structure: bool = True) -> Tuple[List[PreprocessingResult], PreprocessingStats]:
        """
        Preprocess all images in a directory.
        
        Args:
            input_dir: Input directory path
            output_dir: Output directory path
            recursive: Whether to search subdirectories
            overwrite: Whether to overwrite existing files
            preserve_structure: Whether to preserve directory structure
            
        Returns:
            Tuple of (preprocessing results, preprocessing statistics)
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        
        if not input_dir.exists():
            raise ValueError(f"Input directory does not exist: {input_dir}")
        
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all image files
        image_paths = []
        patterns = ['*' + ext for ext in self.SUPPORTED_INPUT_FORMATS]
        
        for pattern in patterns:
            if recursive:
                image_paths.extend(input_dir.rglob(pattern))
            else:
                image_paths.extend(input_dir.glob(pattern))
        
        logger.info(f"Found {len(image_paths)} images in {input_dir}")
        
        # Create input/output path pairs
        image_list = []
        for input_path in image_paths:
            if preserve_structure:
                # Preserve directory structure
                relative_path = input_path.relative_to(input_dir)
                output_path = output_dir / relative_path.with_suffix(self._get_output_extension())
            else:
                # Flatten structure
                output_path = output_dir / (input_path.stem + self._get_output_extension())
            
            image_list.append((input_path, output_path))
        
        # Process images
        return self.batch_preprocess(image_list, overwrite=overwrite)
    
    def _get_output_extension(self) -> str:
        """Get file extension for output format."""
        extension_map = {
            'JPEG': '.jpg',
            'PNG': '.png',
            'BMP': '.bmp',
            'TIFF': '.tiff',
            'WEBP': '.webp'
        }
        return extension_map.get(self.output_format, '.jpg')
    
    def generate_preprocessing_report(self, 
                                    stats: PreprocessingStats, 
                                    output_path: Optional[Path] = None) -> Dict:
        """
        Generate a comprehensive preprocessing report.
        
        Args:
            stats: Preprocessing statistics
            output_path: Optional path to save report as JSON
            
        Returns:
            Dictionary containing the preprocessing report
        """
        report = {
            'summary': {
                'total_images': stats.total_images,
                'successful_images': stats.successful_images,
                'failed_images': stats.failed_images,
                'skipped_images': stats.skipped_images,
                'success_rate': f"{stats.success_rate:.2f}%",
                'total_processing_time': f"{stats.total_processing_time:.2f}s",
                'average_processing_time': f"{stats.total_processing_time/stats.total_images:.4f}s" if stats.total_images > 0 else "0s"
            },
            'file_size_statistics': {
                'total_original_size_mb': f"{stats.total_original_size_mb:.2f}",
                'total_processed_size_mb': f"{stats.total_processed_size_mb:.2f}",
                'total_size_reduction': f"{stats.total_size_reduction:.2f}%",
                'average_size_reduction': f"{stats.average_size_reduction:.2f}%"
            },
            'processing_parameters': {
                'target_size': self.target_size,
                'resize_strategy': self.resize_strategy,
                'output_format': self.output_format,
                'output_quality': self.output_quality,
                'maintain_aspect_ratio': self.maintain_aspect_ratio,
                'num_workers': self.num_workers,
                'batch_size': self.batch_size
            },
            'error_distribution': dict(stats.error_distribution)
        }
        
        if output_path:
            import json
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Preprocessing report saved to {output_path}")
        
        return report


def preprocess_image_directory(input_dir: Union[str, Path],
                             output_dir: Union[str, Path],
                             preprocessor: Optional[ImagePreprocessor] = None,
                             **kwargs) -> Tuple[List[PreprocessingResult], PreprocessingStats]:
    """
    Convenience function to preprocess all images in a directory.
    
    Args:
        input_dir: Input directory path
        output_dir: Output directory path
        preprocessor: ImagePreprocessor instance (creates default if None)
        **kwargs: Additional arguments for preprocessor initialization
        
    Returns:
        Tuple of (preprocessing results, preprocessing statistics)
    """
    if preprocessor is None:
        preprocessor = ImagePreprocessor(**kwargs)
    
    return preprocessor.preprocess_directory(input_dir, output_dir)