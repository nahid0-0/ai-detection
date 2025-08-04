"""
Dataset splitting module for AI detection pipeline.

This module provides robust dataset splitting capabilities including
stratified splitting, class balance validation, data leakage prevention,
and comprehensive statistics generation.
"""

import logging
import random
import shutil
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Set
from dataclasses import dataclass, field
from collections import Counter, defaultdict
import json
import hashlib

try:
    import numpy as np
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available. Using basic splitting methods.")

from ..core.base_classes import ProcessingResult
from ..core.exceptions import ImageValidationError
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class SplitResult(ProcessingResult):
    """Result of dataset splitting operation."""
    splits_created: Dict[str, int] = field(default_factory=dict)
    class_distribution: Dict[str, Dict[str, int]] = field(default_factory=dict)
    split_paths: Dict[str, Path] = field(default_factory=dict)
    balance_score: float = 0.0
    leakage_detected: bool = False
    
    def __post_init__(self):
        """Set success based on whether splits were created."""
        self.success = len(self.splits_created) > 0 and not self.leakage_detected


@dataclass
class SplitConfig:
    """Configuration for dataset splitting."""
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    stratify: bool = True
    shuffle: bool = True
    random_seed: int = 42
    min_samples_per_class: int = 2
    copy_files: bool = True
    preserve_structure: bool = True
    
    def __post_init__(self):
        """Validate split ratios."""
        total_ratio = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")
        
        if any(ratio <= 0 for ratio in [self.train_ratio, self.val_ratio, self.test_ratio]):
            raise ValueError("All split ratios must be positive")


@dataclass
class DatasetStats:
    """Statistics for dataset splitting analysis."""
    total_files: int = 0
    total_classes: int = 0
    class_counts: Dict[str, int] = field(default_factory=dict)
    split_sizes: Dict[str, int] = field(default_factory=dict)
    class_balance_scores: Dict[str, float] = field(default_factory=dict)
    duplicate_files: int = 0
    processing_time: float = 0.0
    
    @property
    def overall_balance_score(self) -> float:
        """Calculate overall class balance score (0-1, higher is better)."""
        if not self.class_counts or len(self.class_counts) <= 1:
            return 1.0
        
        counts = list(self.class_counts.values())
        min_count = min(counts)
        max_count = max(counts)
        
        if max_count == 0:
            return 1.0
        
        return min_count / max_count
    
    @property
    def is_balanced(self) -> bool:
        """Check if dataset is reasonably balanced (>0.5 balance score)."""
        return self.overall_balance_score > 0.5


class DatasetSplitter:
    """
    Robust dataset splitter with class balance validation and leakage prevention.
    
    Features:
    - Stratified splitting to maintain class proportions
    - Class balance validation and reporting
    - Data leakage detection and prevention
    - Support for various data organization patterns
    - Comprehensive statistics and validation
    - Flexible split ratios and configurations
    - File copying or symbolic linking options
    """
    
    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    
    def __init__(self, config: Optional[SplitConfig] = None):
        """
        Initialize DatasetSplitter with configuration.
        
        Args:
            config: SplitConfig object with splitting parameters
        """
        self.config = config or SplitConfig()
        
        # Set random seeds for reproducibility
        random.seed(self.config.random_seed)
        np.random.seed(self.config.random_seed)
        
        logger.info(f"DatasetSplitter initialized with ratios: "
                   f"train={self.config.train_ratio:.2f}, "
                   f"val={self.config.val_ratio:.2f}, "
                   f"test={self.config.test_ratio:.2f}")
    
    def create_splits(self, 
                     data_path: Union[str, Path], 
                     output_path: Union[str, Path],
                     class_column: Optional[str] = None) -> SplitResult:
        """
        Create dataset splits from organized data.
        
        Args:
            data_path: Path to source data directory
            output_path: Path for output splits
            class_column: Column name for class labels (if using CSV/metadata)
            
        Returns:
            SplitResult with splitting details and statistics
        """
        import time
        start_time = time.time()
        
        data_path = Path(data_path)
        output_path = Path(output_path)
        
        result = SplitResult(input_path=data_path)
        
        try:
            # Analyze data structure and collect files
            file_data = self._analyze_data_structure(data_path)
            
            if not file_data:
                result.error_message = "No valid image files found"
                return result
            
            # Detect and handle duplicates
            file_data = self._handle_duplicates(file_data)
            
            # Validate class distribution
            class_stats = self._validate_class_distribution(file_data)
            
            if not self._check_minimum_samples(class_stats):
                result.error_message = f"Some classes have fewer than {self.config.min_samples_per_class} samples"
                return result
            
            # Create stratified splits
            splits = self._create_stratified_splits(file_data)
            
            # Create output directory structure
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Copy/move files to split directories
            split_paths = self._organize_split_files(splits, output_path)
            
            # Validate splits for leakage
            leakage_detected = self._detect_data_leakage(splits)
            
            # Calculate balance scores
            balance_scores = self._calculate_balance_scores(splits)
            
            # Populate result
            result.splits_created = {split: len(files) for split, files in splits.items()}
            result.class_distribution = self._get_class_distribution_by_split(splits)
            result.split_paths = split_paths
            result.balance_score = np.mean(list(balance_scores.values()))
            result.leakage_detected = leakage_detected
            
            if leakage_detected:
                result.error_message = "Data leakage detected between splits"
            
        except Exception as e:
            result.error_message = f"Split creation failed: {str(e)}"
            logger.error(f"Error creating splits: {e}", exc_info=True)
        
        finally:
            result.processing_time = time.time() - start_time
        
        return result
    
    def _analyze_data_structure(self, data_path: Path) -> List[Dict]:
        """
        Analyze data directory structure and collect file information.
        
        Args:
            data_path: Path to data directory
            
        Returns:
            List of file information dictionaries
        """
        file_data = []
        
        # Check if data is organized by class directories
        if self._is_class_directory_structure(data_path):
            logger.info("Detected class-based directory structure")
            
            for class_dir in data_path.iterdir():
                if class_dir.is_dir():
                    class_name = class_dir.name
                    
                    # Find all image files in class directory
                    for ext in self.SUPPORTED_FORMATS:
                        for file_path in class_dir.rglob(f'*{ext}'):
                            if file_path.is_file():
                                file_data.append({
                                    'path': file_path,
                                    'class': class_name,
                                    'relative_path': file_path.relative_to(data_path),
                                    'hash': self._calculate_file_hash(file_path)
                                })
        
        else:
            logger.info("Detected flat directory structure")
            
            # Try to infer class from filename patterns
            for ext in self.SUPPORTED_FORMATS:
                for file_path in data_path.rglob(f'*{ext}'):
                    if file_path.is_file():
                        class_name = self._infer_class_from_filename(file_path)
                        
                        file_data.append({
                            'path': file_path,
                            'class': class_name,
                            'relative_path': file_path.relative_to(data_path),
                            'hash': self._calculate_file_hash(file_path)
                        })
        
        logger.info(f"Found {len(file_data)} files across {len(set(f['class'] for f in file_data))} classes")
        return file_data
    
    def _is_class_directory_structure(self, data_path: Path) -> bool:
        """Check if data follows class-based directory structure."""
        subdirs = [d for d in data_path.iterdir() if d.is_dir()]
        
        if len(subdirs) < 2:
            return False
        
        # Check if subdirectories contain image files
        for subdir in subdirs[:3]:  # Check first 3 subdirs
            has_images = any(
                subdir.rglob(f'*{ext}') 
                for ext in self.SUPPORTED_FORMATS
            )
            if not has_images:
                return False
        
        return True
    
    def _infer_class_from_filename(self, file_path: Path) -> str:
        """
        Infer class label from filename patterns.
        
        Args:
            file_path: Path to image file
            
        Returns:
            Inferred class name
        """
        filename = file_path.stem.lower()
        
        # Common patterns for AI-generated vs real images
        if any(keyword in filename for keyword in ['fake', 'generated', 'ai', 'synthetic', 'gan']):
            return 'fake'
        elif any(keyword in filename for keyword in ['real', 'authentic', 'original', 'natural']):
            return 'real'
        elif 'real' in str(file_path.parent).lower():
            return 'real'
        elif 'fake' in str(file_path.parent).lower():
            return 'fake'
        else:
            # Default classification based on parent directory
            return file_path.parent.name.lower()
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate MD5 hash of file for duplicate detection."""
        try:
            hash_md5 = hashlib.md5()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            logger.warning(f"Could not calculate hash for {file_path}: {e}")
            return str(file_path)  # Fallback to path string
    
    def _handle_duplicates(self, file_data: List[Dict]) -> List[Dict]:
        """Remove duplicate files based on hash."""
        seen_hashes = set()
        unique_files = []
        duplicates = 0
        
        for file_info in file_data:
            file_hash = file_info['hash']
            if file_hash not in seen_hashes:
                seen_hashes.add(file_hash)
                unique_files.append(file_info)
            else:
                duplicates += 1
                logger.debug(f"Duplicate detected: {file_info['path']}")
        
        if duplicates > 0:
            logger.info(f"Removed {duplicates} duplicate files")
        
        return unique_files
    
    def _validate_class_distribution(self, file_data: List[Dict]) -> Dict[str, int]:
        """Validate class distribution and return statistics."""
        class_counts = Counter(f['class'] for f in file_data)
        
        logger.info("Class distribution:")
        for class_name, count in sorted(class_counts.items()):
            logger.info(f"  {class_name}: {count} files")
        
        return dict(class_counts)
    
    def _check_minimum_samples(self, class_stats: Dict[str, int]) -> bool:
        """Check if all classes have minimum required samples."""
        min_samples = self.config.min_samples_per_class
        
        insufficient_classes = [
            class_name for class_name, count in class_stats.items()
            if count < min_samples
        ]
        
        if insufficient_classes:
            logger.error(f"Classes with insufficient samples (<{min_samples}): {insufficient_classes}")
            return False
        
        return True 
   
    def _create_stratified_splits(self, file_data: List[Dict]) -> Dict[str, List[Dict]]:
        """
        Create stratified splits maintaining class proportions.
        
        Args:
            file_data: List of file information dictionaries
            
        Returns:
            Dictionary mapping split names to file lists
        """
        # Group files by class
        class_groups = defaultdict(list)
        for file_info in file_data:
            class_groups[file_info['class']].append(file_info)
        
        splits = {'train': [], 'val': [], 'test': []}
        
        # Split each class separately to maintain proportions
        for class_name, class_files in class_groups.items():
            if self.config.shuffle:
                random.shuffle(class_files)
            
            n_files = len(class_files)
            
            # Calculate split sizes
            n_train = int(n_files * self.config.train_ratio)
            n_val = int(n_files * self.config.val_ratio)
            n_test = n_files - n_train - n_val  # Remainder goes to test
            
            # Ensure minimum samples per split
            if n_train == 0 and n_files > 0:
                n_train = 1
                n_val = max(0, n_val - 1)
            if n_val == 0 and n_files > 1:
                n_val = 1
                n_test = max(0, n_test - 1)
            
            # Create splits
            train_files = class_files[:n_train]
            val_files = class_files[n_train:n_train + n_val]
            test_files = class_files[n_train + n_val:]
            
            splits['train'].extend(train_files)
            splits['val'].extend(val_files)
            splits['test'].extend(test_files)
            
            logger.debug(f"Class {class_name}: {len(train_files)} train, "
                        f"{len(val_files)} val, {len(test_files)} test")
        
        # Shuffle splits if requested
        if self.config.shuffle:
            for split_files in splits.values():
                random.shuffle(split_files)
        
        logger.info(f"Created splits: train={len(splits['train'])}, "
                   f"val={len(splits['val'])}, test={len(splits['test'])}")
        
        return splits
    
    def _organize_split_files(self, splits: Dict[str, List[Dict]], output_path: Path) -> Dict[str, Path]:
        """
        Organize files into split directories.
        
        Args:
            splits: Dictionary mapping split names to file lists
            output_path: Base output directory
            
        Returns:
            Dictionary mapping split names to their directory paths
        """
        split_paths = {}
        
        for split_name, file_list in splits.items():
            split_dir = output_path / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            split_paths[split_name] = split_dir
            
            # Organize files by class if preserving structure
            if self.config.preserve_structure:
                for file_info in file_list:
                    class_name = file_info['class']
                    class_dir = split_dir / class_name
                    class_dir.mkdir(parents=True, exist_ok=True)
                    
                    dest_path = class_dir / file_info['path'].name
                    
                    if self.config.copy_files:
                        shutil.copy2(file_info['path'], dest_path)
                    else:
                        # Create symbolic link
                        if dest_path.exists():
                            dest_path.unlink()
                        dest_path.symlink_to(file_info['path'].absolute())
            
            else:
                # Flat structure
                for i, file_info in enumerate(file_list):
                    class_name = file_info['class']
                    original_name = file_info['path'].stem
                    extension = file_info['path'].suffix
                    
                    dest_path = split_dir / f"{class_name}_{original_name}_{i:04d}{extension}"
                    
                    if self.config.copy_files:
                        shutil.copy2(file_info['path'], dest_path)
                    else:
                        if dest_path.exists():
                            dest_path.unlink()
                        dest_path.symlink_to(file_info['path'].absolute())
        
        return split_paths
    
    def _detect_data_leakage(self, splits: Dict[str, List[Dict]]) -> bool:
        """
        Detect potential data leakage between splits.
        
        Args:
            splits: Dictionary mapping split names to file lists
            
        Returns:
            True if leakage detected, False otherwise
        """
        # Check for identical files across splits using hashes
        split_hashes = {}
        
        for split_name, file_list in splits.items():
            split_hashes[split_name] = set(f['hash'] for f in file_list)
        
        leakage_detected = False
        
        # Check all pairs of splits
        split_names = list(splits.keys())
        for i, split1 in enumerate(split_names):
            for split2 in split_names[i+1:]:
                common_hashes = split_hashes[split1] & split_hashes[split2]
                
                if common_hashes:
                    logger.error(f"Data leakage detected between {split1} and {split2}: "
                               f"{len(common_hashes)} identical files")
                    leakage_detected = True
        
        if not leakage_detected:
            logger.info("No data leakage detected between splits")
        
        return leakage_detected
    
    def _calculate_balance_scores(self, splits: Dict[str, List[Dict]]) -> Dict[str, float]:
        """
        Calculate class balance scores for each split.
        
        Args:
            splits: Dictionary mapping split names to file lists
            
        Returns:
            Dictionary mapping split names to balance scores
        """
        balance_scores = {}
        
        for split_name, file_list in splits.items():
            class_counts = Counter(f['class'] for f in file_list)
            
            if len(class_counts) <= 1:
                balance_scores[split_name] = 1.0
            else:
                counts = list(class_counts.values())
                min_count = min(counts)
                max_count = max(counts)
                balance_scores[split_name] = min_count / max_count if max_count > 0 else 0.0
        
        return balance_scores
    
    def _get_class_distribution_by_split(self, splits: Dict[str, List[Dict]]) -> Dict[str, Dict[str, int]]:
        """Get class distribution for each split."""
        distribution = {}
        
        for split_name, file_list in splits.items():
            class_counts = Counter(f['class'] for f in file_list)
            distribution[split_name] = dict(class_counts)
        
        return distribution
    
    def validate_splits(self, splits_path: Union[str, Path]) -> SplitResult:
        """
        Validate existing dataset splits.
        
        Args:
            splits_path: Path to directory containing splits
            
        Returns:
            SplitResult with validation details
        """
        splits_path = Path(splits_path)
        result = SplitResult(input_path=splits_path)
        
        try:
            if not splits_path.exists():
                result.error_message = "Splits directory does not exist"
                return result
            
            # Find split directories
            split_dirs = [d for d in splits_path.iterdir() if d.is_dir()]
            
            if not split_dirs:
                result.error_message = "No split directories found"
                return result
            
            # Analyze each split
            splits_data = {}
            for split_dir in split_dirs:
                split_name = split_dir.name
                file_data = self._analyze_data_structure(split_dir)
                splits_data[split_name] = file_data
            
            # Validate splits
            result.splits_created = {name: len(files) for name, files in splits_data.items()}
            result.class_distribution = self._get_class_distribution_by_split(splits_data)
            result.leakage_detected = self._detect_data_leakage(splits_data)
            
            balance_scores = self._calculate_balance_scores(splits_data)
            result.balance_score = np.mean(list(balance_scores.values()))
            
            if result.leakage_detected:
                result.error_message = "Data leakage detected in existing splits"
            
        except Exception as e:
            result.error_message = f"Split validation failed: {str(e)}"
            logger.error(f"Error validating splits: {e}", exc_info=True)
        
        return result
    
    def generate_split_report(self, 
                            result: SplitResult, 
                            output_path: Optional[Path] = None) -> Dict:
        """
        Generate comprehensive split report.
        
        Args:
            result: SplitResult from splitting operation
            output_path: Optional path to save report as JSON
            
        Returns:
            Dictionary containing the split report
        """
        report = {
            'summary': {
                'total_files': sum(result.splits_created.values()),
                'splits_created': dict(result.splits_created),
                'overall_balance_score': f"{result.balance_score:.3f}",
                'leakage_detected': result.leakage_detected,
                'processing_time': f"{result.processing_time:.2f}s"
            },
            'class_distribution': result.class_distribution,
            'split_configuration': {
                'train_ratio': self.config.train_ratio,
                'val_ratio': self.config.val_ratio,
                'test_ratio': self.config.test_ratio,
                'stratify': self.config.stratify,
                'shuffle': self.config.shuffle,
                'random_seed': self.config.random_seed,
                'min_samples_per_class': self.config.min_samples_per_class
            },
            'validation_results': {
                'all_classes_sufficient': all(
                    sum(class_counts.values()) >= self.config.min_samples_per_class
                    for class_counts in result.class_distribution.values()
                ),
                'balanced_splits': result.balance_score > 0.5,
                'no_data_leakage': not result.leakage_detected
            }
        }
        
        # Add detailed class analysis
        if result.class_distribution:
            all_classes = set()
            for split_classes in result.class_distribution.values():
                all_classes.update(split_classes.keys())
            
            class_analysis = {}
            for class_name in all_classes:
                class_totals = {}
                for split_name, split_classes in result.class_distribution.items():
                    class_totals[split_name] = split_classes.get(class_name, 0)
                
                total_class_samples = sum(class_totals.values())
                class_analysis[class_name] = {
                    'total_samples': total_class_samples,
                    'split_distribution': class_totals,
                    'split_percentages': {
                        split: f"{(count/total_class_samples*100):.1f}%" if total_class_samples > 0 else "0%"
                        for split, count in class_totals.items()
                    }
                }
            
            report['class_analysis'] = class_analysis
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Split report saved to {output_path}")
        
        return report


def create_dataset_splits(data_path: Union[str, Path],
                         output_path: Union[str, Path],
                         config: Optional[SplitConfig] = None) -> SplitResult:
    """
    Convenience function to create dataset splits.
    
    Args:
        data_path: Path to source data directory
        output_path: Path for output splits
        config: Optional SplitConfig for customization
        
    Returns:
        SplitResult with splitting details
    """
    splitter = DatasetSplitter(config)
    return splitter.create_splits(data_path, output_path)


def validate_dataset_splits(splits_path: Union[str, Path],
                          config: Optional[SplitConfig] = None) -> SplitResult:
    """
    Convenience function to validate existing dataset splits.
    
    Args:
        splits_path: Path to directory containing splits
        config: Optional SplitConfig for validation parameters
        
    Returns:
        SplitResult with validation details
    """
    splitter = DatasetSplitter(config)
    return splitter.validate_splits(splits_path)