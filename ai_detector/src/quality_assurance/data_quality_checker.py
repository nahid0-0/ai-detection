"""
Data quality checking module for AI detection pipeline.

This module provides comprehensive data quality assessment capabilities including
statistical analysis, anomaly detection, data integrity validation, and quality
scoring with actionable recommendations.
"""

import logging
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Any
from dataclasses import dataclass, field
from enum import Enum
import warnings

try:
    import numpy as np
    import pandas as pd
    from scipy import stats
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    import matplotlib.pyplot as plt
    import seaborn as sns
    ANALYSIS_LIBS_AVAILABLE = True
except ImportError:
    ANALYSIS_LIBS_AVAILABLE = False
    print("Warning: Analysis libraries not available. Some quality checks will be limited.")

from ..core.base_classes import ProcessingResult
from ..core.exceptions import FeatureExtractionError
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)


class QualityLevel(Enum):
    """Data quality levels."""
    EXCELLENT = "excellent"  # 90-100%
    GOOD = "good"           # 70-89%
    FAIR = "fair"           # 50-69%
    POOR = "poor"           # 30-49%
    CRITICAL = "critical"   # 0-29%


class DataType(Enum):
    """Types of data being analyzed."""
    IMAGES = "images"
    FEATURES = "features"
    PROCESSED_DATA = "processed_data"
    MIXED = "mixed"


@dataclass
class QualityConfig:
    """Configuration for data quality checking."""
    # General parameters
    data_type: DataType = DataType.MIXED
    enable_statistical_analysis: bool = True
    enable_anomaly_detection: bool = True
    enable_distribution_analysis: bool = True
    
    # Statistical thresholds
    missing_data_threshold: float = 0.05  # 5% missing data threshold
    outlier_threshold: float = 0.1        # 10% outlier threshold
    correlation_threshold: float = 0.95   # High correlation threshold
    variance_threshold: float = 1e-6      # Minimum variance threshold
    
    # Anomaly detection parameters
    anomaly_contamination: float = 0.1
    anomaly_method: str = 'isolation_forest'  # 'isolation_forest', 'zscore', 'iqr'
    
    # Distribution analysis parameters
    normality_alpha: float = 0.05
    distribution_bins: int = 50
    
    # Quality scoring weights
    completeness_weight: float = 0.25
    consistency_weight: float = 0.25
    validity_weight: float = 0.25
    accuracy_weight: float = 0.25
    
    def __post_init__(self):
        """Validate configuration parameters."""
        weights_sum = (self.completeness_weight + self.consistency_weight + 
                      self.validity_weight + self.accuracy_weight)
        if abs(weights_sum - 1.0) > 1e-6:
            raise ValueError(f"Quality weights must sum to 1.0, got {weights_sum}")


@dataclass
class QualityResult:
    """Result of data quality assessment."""
    overall_score: float = 0.0
    quality_level: QualityLevel = QualityLevel.CRITICAL
    
    # Component scores
    completeness_score: float = 0.0
    consistency_score: float = 0.0
    validity_score: float = 0.0
    accuracy_score: float = 0.0
    
    # Detailed metrics
    total_samples: int = 0
    missing_data_ratio: float = 0.0
    outlier_ratio: float = 0.0
    duplicate_ratio: float = 0.0
    
    # Issues and recommendations
    quality_issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    
    # Statistical information
    statistical_summary: Dict[str, Any] = field(default_factory=dict)
    anomaly_indices: List[int] = field(default_factory=list)
    
    # Processing metadata
    processing_time: float = 0.0
    data_type: Optional[DataType] = None
    
    def __post_init__(self):
        """Determine quality level from overall score."""
        if self.overall_score >= 0.9:
            self.quality_level = QualityLevel.EXCELLENT
        elif self.overall_score >= 0.7:
            self.quality_level = QualityLevel.GOOD
        elif self.overall_score >= 0.5:
            self.quality_level = QualityLevel.FAIR
        elif self.overall_score >= 0.3:
            self.quality_level = QualityLevel.POOR
        else:
            self.quality_level = QualityLevel.CRITICAL


@dataclass
class QualityStats:
    """Statistics from batch quality assessment."""
    total_datasets: int = 0
    quality_distribution: Dict[QualityLevel, int] = field(default_factory=dict)
    average_scores: Dict[str, float] = field(default_factory=dict)
    common_issues: Dict[str, int] = field(default_factory=dict)
    processing_time: float = 0.0
    
    @property
    def overall_quality_score(self) -> float:
        """Calculate overall quality score across all datasets."""
        return self.average_scores.get('overall', 0.0)


class DataQualityChecker:
    """
    Comprehensive data quality checker with statistical analysis and recommendations.
    
    Features:
    - Multi-dimensional quality assessment (completeness, consistency, validity, accuracy)
    - Statistical analysis and distribution testing
    - Anomaly detection using multiple methods
    - Data integrity validation
    - Quality scoring with actionable recommendations
    - Support for different data types (images, features, processed data)
    - Batch processing with comprehensive reporting
    - Visualization capabilities for quality metrics
    """
    
    def __init__(self, config: Optional[QualityConfig] = None):
        """
        Initialize DataQualityChecker with configuration.
        
        Args:
            config: QualityConfig object with assessment parameters
        """
        self.config = config or QualityConfig()
        
        if not ANALYSIS_LIBS_AVAILABLE:
            logger.warning("Analysis libraries not available. Some quality checks will be limited.")
            self.config.enable_statistical_analysis = False
            self.config.enable_anomaly_detection = False
        
        logger.info(f"DataQualityChecker initialized for {self.config.data_type.value} data")
    
    def check_image_quality(self, image_path: Union[str, Path]) -> QualityResult:
        """
        Check quality of a single image file.
        
        Args:
            image_path: Path to image file
            
        Returns:
            QualityResult with image quality assessment
        """
        start_time = time.time()
        image_path = Path(image_path)
        
        result = QualityResult(
            data_type=DataType.IMAGES,
            total_samples=1
        )
        
        try:
            # Check file existence and accessibility
            if not image_path.exists():
                result.quality_issues.append("Image file does not exist")
                result.completeness_score = 0.0
                return result
            
            # Check file size
            file_size = image_path.stat().st_size
            if file_size == 0:
                result.quality_issues.append("Image file is empty")
                result.validity_score = 0.0
            elif file_size < 1024:  # Less than 1KB
                result.quality_issues.append("Image file is suspiciously small")
                result.validity_score = 0.5
            else:
                result.validity_score = 1.0
            
            # Try to load and analyze image
            try:
                from PIL import Image
                with Image.open(image_path) as img:
                    # Basic image properties
                    width, height = img.size
                    mode = img.mode
                    
                    # Check image dimensions
                    if width < 32 or height < 32:
                        result.quality_issues.append(f"Image dimensions too small: {width}x{height}")
                        result.accuracy_score = 0.3
                    elif width > 8192 or height > 8192:
                        result.quality_issues.append(f"Image dimensions very large: {width}x{height}")
                        result.accuracy_score = 0.8
                    else:
                        result.accuracy_score = 1.0
                    
                    # Check image mode
                    if mode not in ['RGB', 'RGBA', 'L']:
                        result.quality_issues.append(f"Unusual image mode: {mode}")
                        result.consistency_score = 0.7
                    else:
                        result.consistency_score = 1.0
                    
                    # Check for image corruption
                    try:
                        img.load()
                        img.verify()
                        result.completeness_score = 1.0
                    except Exception as e:
                        result.quality_issues.append(f"Image corruption detected: {str(e)}")
                        result.completeness_score = 0.0
                    
                    # Store statistical summary
                    result.statistical_summary = {
                        'width': width,
                        'height': height,
                        'mode': mode,
                        'file_size_bytes': file_size,
                        'aspect_ratio': width / height if height > 0 else 0
                    }
                    
            except Exception as e:
                result.quality_issues.append(f"Cannot load image: {str(e)}")
                result.completeness_score = 0.0
                result.validity_score = 0.0
            
            # Calculate overall score
            result.overall_score = self._calculate_overall_score(result)
            
            # Generate recommendations
            result.recommendations = self._generate_image_recommendations(result)
            
        except Exception as e:
            result.quality_issues.append(f"Quality check failed: {str(e)}")
            logger.error(f"Error checking image quality for {image_path}: {e}")
        
        finally:
            result.processing_time = time.time() - start_time
        
        return result
    
    def check_feature_quality(self, features: np.ndarray, feature_names: Optional[List[str]] = None) -> QualityResult:
        """
        Check quality of feature data.
        
        Args:
            features: Feature array (samples x features)
            feature_names: Optional list of feature names
            
        Returns:
            QualityResult with feature quality assessment
        """
        start_time = time.time()
        
        # Ensure 2D array
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        result = QualityResult(
            data_type=DataType.FEATURES,
            total_samples=features.shape[0]
        )
        
        try:
            # Completeness assessment
            result.completeness_score = self._assess_completeness(features, result)
            
            # Consistency assessment
            result.consistency_score = self._assess_consistency(features, result)
            
            # Validity assessment
            result.validity_score = self._assess_validity(features, result)
            
            # Accuracy assessment (statistical properties)
            result.accuracy_score = self._assess_accuracy(features, result)
            
            # Anomaly detection
            if self.config.enable_anomaly_detection:
                result.anomaly_indices = self._detect_anomalies(features)
                result.outlier_ratio = len(result.anomaly_indices) / features.shape[0]
            
            # Statistical analysis
            if self.config.enable_statistical_analysis:
                result.statistical_summary = self._compute_statistical_summary(features, feature_names)
            
            # Calculate overall score
            result.overall_score = self._calculate_overall_score(result)
            
            # Generate recommendations
            result.recommendations = self._generate_feature_recommendations(result, features)
            
        except Exception as e:
            result.quality_issues.append(f"Feature quality check failed: {str(e)}")
            logger.error(f"Error checking feature quality: {e}")
        
        finally:
            result.processing_time = time.time() - start_time
        
        return result
    
    def _assess_completeness(self, features: np.ndarray, result: QualityResult) -> float:
        """Assess data completeness (missing values, etc.)."""
        try:
            # Check for NaN values
            nan_count = np.sum(~np.isfinite(features))
            total_values = features.size
            
            if nan_count > 0:
                missing_ratio = nan_count / total_values
                result.missing_data_ratio = missing_ratio
                result.quality_issues.append(f"Missing data: {missing_ratio:.2%} of values")
                
                if missing_ratio > self.config.missing_data_threshold:
                    return max(0.0, 1.0 - missing_ratio * 2)  # Penalize heavily
                else:
                    return 1.0 - missing_ratio
            
            return 1.0
            
        except Exception as e:
            logger.warning(f"Completeness assessment failed: {e}")
            return 0.5
    
    def _assess_consistency(self, features: np.ndarray, result: QualityResult) -> float:
        """Assess data consistency (duplicates, variance, etc.)."""
        try:
            score = 1.0
            
            # Check for duplicate samples
            if features.shape[0] > 1:
                unique_samples = np.unique(features, axis=0)
                duplicate_ratio = 1.0 - (len(unique_samples) / features.shape[0])
                result.duplicate_ratio = duplicate_ratio
                
                if duplicate_ratio > 0.1:  # More than 10% duplicates
                    result.quality_issues.append(f"High duplicate ratio: {duplicate_ratio:.2%}")
                    score -= duplicate_ratio * 0.5
            
            # Check for zero variance features
            if features.shape[1] > 1:
                variances = np.var(features, axis=0)
                zero_var_count = np.sum(variances < self.config.variance_threshold)
                
                if zero_var_count > 0:
                    zero_var_ratio = zero_var_count / features.shape[1]
                    result.quality_issues.append(f"Zero variance features: {zero_var_count}/{features.shape[1]}")
                    score -= zero_var_ratio * 0.3
            
            return max(0.0, score)
            
        except Exception as e:
            logger.warning(f"Consistency assessment failed: {e}")
            return 0.5
    
    def _assess_validity(self, features: np.ndarray, result: QualityResult) -> float:
        """Assess data validity (ranges, types, etc.)."""
        try:
            score = 1.0
            
            # Check for infinite values
            inf_count = np.sum(np.isinf(features))
            if inf_count > 0:
                inf_ratio = inf_count / features.size
                result.quality_issues.append(f"Infinite values: {inf_count} ({inf_ratio:.2%})")
                score -= inf_ratio * 2  # Heavy penalty for infinite values
            
            # Check for extreme values
            if np.isfinite(features).all():
                # Check for values that are extremely large
                abs_features = np.abs(features)
                max_val = np.max(abs_features)
                
                if max_val > 1e6:
                    result.quality_issues.append(f"Extremely large values detected: max={max_val:.2e}")
                    score -= 0.2
                elif max_val > 1e3:
                    result.quality_issues.append(f"Large values detected: max={max_val:.2e}")
                    score -= 0.1
            
            return max(0.0, score)
            
        except Exception as e:
            logger.warning(f"Validity assessment failed: {e}")
            return 0.5
    
    def _assess_accuracy(self, features: np.ndarray, result: QualityResult) -> float:
        """Assess data accuracy through statistical properties."""
        try:
            score = 1.0
            
            if not ANALYSIS_LIBS_AVAILABLE:
                return 0.8  # Default score when analysis libs not available
            
            # Check distribution properties
            if self.config.enable_distribution_analysis and features.shape[0] > 10:
                for col in range(min(features.shape[1], 10)):  # Check first 10 features
                    col_data = features[:, col]
                    finite_data = col_data[np.isfinite(col_data)]
                    
                    if len(finite_data) > 10:
                        # Check for extreme skewness
                        skewness = stats.skew(finite_data)
                        if abs(skewness) > 5:
                            result.quality_issues.append(f"Extreme skewness in feature {col}: {skewness:.2f}")
                            score -= 0.05
                        
                        # Check for extreme kurtosis
                        kurt = stats.kurtosis(finite_data)
                        if abs(kurt) > 20:
                            result.quality_issues.append(f"Extreme kurtosis in feature {col}: {kurt:.2f}")
                            score -= 0.05
            
            return max(0.0, score)
            
        except Exception as e:
            logger.warning(f"Accuracy assessment failed: {e}")
            return 0.5
    
    def _detect_anomalies(self, features: np.ndarray) -> List[int]:
        """Detect anomalous samples in the data."""
        if not ANALYSIS_LIBS_AVAILABLE or features.shape[0] < 3:
            return []
        
        try:
            if self.config.anomaly_method == 'isolation_forest':
                detector = IsolationForest(
                    contamination=self.config.anomaly_contamination,
                    random_state=42
                )
                anomaly_labels = detector.fit_predict(features)
                return np.where(anomaly_labels == -1)[0].tolist()
                
            elif self.config.anomaly_method == 'zscore':
                # Z-score based anomaly detection
                z_scores = np.abs(stats.zscore(features, axis=0, nan_policy='omit'))
                anomaly_mask = np.any(z_scores > 3, axis=1)
                return np.where(anomaly_mask)[0].tolist()
                
            elif self.config.anomaly_method == 'iqr':
                # IQR based anomaly detection
                Q1 = np.percentile(features, 25, axis=0)
                Q3 = np.percentile(features, 75, axis=0)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                anomaly_mask = np.any((features < lower_bound) | (features > upper_bound), axis=1)
                return np.where(anomaly_mask)[0].tolist()
            
        except Exception as e:
            logger.warning(f"Anomaly detection failed: {e}")
        
        return []
    
    def _compute_statistical_summary(self, features: np.ndarray, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Compute comprehensive statistical summary."""
        try:
            summary = {
                'shape': features.shape,
                'total_samples': features.shape[0],
                'total_features': features.shape[1],
                'data_type': str(features.dtype)
            }
            
            # Basic statistics
            finite_features = features[np.isfinite(features)]
            if len(finite_features) > 0:
                summary.update({
                    'mean': float(np.mean(finite_features)),
                    'std': float(np.std(finite_features)),
                    'min': float(np.min(finite_features)),
                    'max': float(np.max(finite_features)),
                    'median': float(np.median(finite_features))
                })
            
            # Per-feature statistics (for first few features)
            if features.shape[1] > 0:
                n_features_to_analyze = min(features.shape[1], 10)
                feature_stats = {}
                
                for i in range(n_features_to_analyze):
                    col_data = features[:, i]
                    finite_col = col_data[np.isfinite(col_data)]
                    
                    if len(finite_col) > 0:
                        feature_name = feature_names[i] if feature_names and i < len(feature_names) else f"feature_{i}"
                        feature_stats[feature_name] = {
                            'mean': float(np.mean(finite_col)),
                            'std': float(np.std(finite_col)),
                            'min': float(np.min(finite_col)),
                            'max': float(np.max(finite_col)),
                            'missing_count': int(np.sum(~np.isfinite(col_data)))
                        }
                
                summary['feature_statistics'] = feature_stats
            
            return summary
            
        except Exception as e:
            logger.warning(f"Statistical summary computation failed: {e}")
            return {'error': str(e)}
    
    def _calculate_overall_score(self, result: QualityResult) -> float:
        """Calculate weighted overall quality score."""
        try:
            overall_score = (
                result.completeness_score * self.config.completeness_weight +
                result.consistency_score * self.config.consistency_weight +
                result.validity_score * self.config.validity_weight +
                result.accuracy_score * self.config.accuracy_weight
            )
            
            return max(0.0, min(1.0, overall_score))
            
        except Exception as e:
            logger.warning(f"Overall score calculation failed: {e}")
            return 0.0  
  
    def _generate_image_recommendations(self, result: QualityResult) -> List[str]:
        """Generate recommendations for image quality improvement."""
        recommendations = []
        
        if result.completeness_score < 0.8:
            recommendations.append("Check image file integrity and consider re-downloading corrupted images")
        
        if result.validity_score < 0.8:
            recommendations.append("Validate image file formats and consider format conversion if needed")
        
        if result.consistency_score < 0.8:
            recommendations.append("Standardize image properties (format, color mode) across dataset")
        
        if result.accuracy_score < 0.8:
            recommendations.append("Review image dimensions and consider resizing to standard dimensions")
        
        if result.overall_score < 0.5:
            recommendations.append("Consider excluding this image from the dataset due to quality issues")
        
        return recommendations
    
    def _generate_feature_recommendations(self, result: QualityResult, features: np.ndarray) -> List[str]:
        """Generate recommendations for feature quality improvement."""
        recommendations = []
        
        if result.missing_data_ratio > self.config.missing_data_threshold:
            recommendations.append("Handle missing values through imputation or sample removal")
        
        if result.duplicate_ratio > 0.1:
            recommendations.append("Remove duplicate samples to improve data quality")
        
        if result.outlier_ratio > self.config.outlier_threshold:
            recommendations.append("Consider outlier removal or robust scaling methods")
        
        if len(result.anomaly_indices) > 0:
            recommendations.append(f"Investigate {len(result.anomaly_indices)} anomalous samples")
        
        if result.consistency_score < 0.7:
            recommendations.append("Apply feature scaling or normalization to improve consistency")
        
        if result.validity_score < 0.7:
            recommendations.append("Clean data by handling infinite values and extreme outliers")
        
        if result.overall_score < 0.5:
            recommendations.append("Consider feature re-extraction or data preprocessing improvements")
        elif result.overall_score < 0.7:
            recommendations.append("Apply data cleaning techniques to improve quality")
        
        return recommendations
    
    def batch_check_quality(self, 
                           data_items: List[Union[Path, np.ndarray]], 
                           data_type: Optional[DataType] = None,
                           show_progress: bool = True) -> Tuple[List[QualityResult], QualityStats]:
        """
        Check quality of multiple data items in batch.
        
        Args:
            data_items: List of data items (paths for images, arrays for features)
            data_type: Type of data being processed
            show_progress: Whether to show progress updates
            
        Returns:
            Tuple of (quality results, quality statistics)
        """
        start_time = time.time()
        
        # Determine data type if not specified
        if data_type is None:
            if all(isinstance(item, (str, Path)) for item in data_items):
                data_type = DataType.IMAGES
            elif all(isinstance(item, np.ndarray) for item in data_items):
                data_type = DataType.FEATURES
            else:
                data_type = DataType.MIXED
        
        logger.info(f"Starting batch quality check for {len(data_items)} {data_type.value} items")
        
        results = []
        stats = QualityStats(total_datasets=len(data_items))
        
        # Initialize quality distribution
        for level in QualityLevel:
            stats.quality_distribution[level] = 0
        
        # Process each item
        for i, item in enumerate(data_items):
            try:
                if data_type == DataType.IMAGES or isinstance(item, (str, Path)):
                    result = self.check_image_quality(item)
                elif data_type == DataType.FEATURES or isinstance(item, np.ndarray):
                    result = self.check_feature_quality(item)
                else:
                    # Mixed type - try to determine automatically
                    if isinstance(item, (str, Path)):
                        result = self.check_image_quality(item)
                    elif isinstance(item, np.ndarray):
                        result = self.check_feature_quality(item)
                    else:
                        result = QualityResult()
                        result.quality_issues.append(f"Unsupported data type: {type(item)}")
                
                results.append(result)
                
                # Update statistics
                stats.quality_distribution[result.quality_level] += 1
                
                # Track common issues
                for issue in result.quality_issues:
                    issue_type = issue.split(':')[0] if ':' in issue else issue
                    stats.common_issues[issue_type] = stats.common_issues.get(issue_type, 0) + 1
                
            except Exception as e:
                error_result = QualityResult()
                error_result.quality_issues.append(f"Processing failed: {str(e)}")
                results.append(error_result)
                stats.quality_distribution[QualityLevel.CRITICAL] += 1
                logger.error(f"Error processing item {i}: {e}")
            
            if show_progress and (i + 1) % 50 == 0:
                logger.info(f"Processed {i + 1}/{len(data_items)} items "
                           f"({(i + 1)/len(data_items)*100:.1f}%)")
        
        # Calculate average scores
        if results:
            stats.average_scores = {
                'overall': np.mean([r.overall_score for r in results]),
                'completeness': np.mean([r.completeness_score for r in results]),
                'consistency': np.mean([r.consistency_score for r in results]),
                'validity': np.mean([r.validity_score for r in results]),
                'accuracy': np.mean([r.accuracy_score for r in results])
            }
        
        stats.processing_time = time.time() - start_time
        
        logger.info(f"Batch quality check completed: average score {stats.overall_quality_score:.3f} "
                   f"in {stats.processing_time:.2f}s")
        
        return results, stats
    
    def generate_quality_report(self, 
                              stats: QualityStats, 
                              results: Optional[List[QualityResult]] = None,
                              output_path: Optional[Path] = None) -> Dict[str, Any]:
        """
        Generate comprehensive quality assessment report.
        
        Args:
            stats: QualityStats from batch assessment
            results: Optional list of individual results for detailed analysis
            output_path: Optional path to save report as JSON
            
        Returns:
            Dictionary containing the quality report
        """
        report = {
            'summary': {
                'total_datasets': stats.total_datasets,
                'overall_quality_score': f"{stats.overall_quality_score:.3f}",
                'processing_time': f"{stats.processing_time:.2f}s",
                'average_time_per_item': f"{stats.processing_time/stats.total_datasets:.4f}s" if stats.total_datasets > 0 else "0s"
            },
            'quality_distribution': {
                level.value: count for level, count in stats.quality_distribution.items()
            },
            'average_scores': {
                score_type: f"{score:.3f}" for score_type, score in stats.average_scores.items()
            },
            'issue_analysis': {
                'common_issues': dict(stats.common_issues),
                'total_issues': sum(stats.common_issues.values()),
                'most_common_issue': max(stats.common_issues.items(), key=lambda x: x[1])[0] if stats.common_issues else None
            },
            'configuration': {
                'data_type': self.config.data_type.value,
                'missing_data_threshold': self.config.missing_data_threshold,
                'outlier_threshold': self.config.outlier_threshold,
                'anomaly_method': self.config.anomaly_method,
                'quality_weights': {
                    'completeness': self.config.completeness_weight,
                    'consistency': self.config.consistency_weight,
                    'validity': self.config.validity_weight,
                    'accuracy': self.config.accuracy_weight
                }
            }
        }
        
        # Add detailed analysis if results provided
        if results:
            report['detailed_analysis'] = self._generate_detailed_analysis(results)
        
        # Add recommendations
        report['recommendations'] = self._generate_batch_recommendations(stats, results)
        
        if output_path:
            import json
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Quality report saved to {output_path}")
        
        return report
    
    def _generate_detailed_analysis(self, results: List[QualityResult]) -> Dict[str, Any]:
        """Generate detailed analysis from individual results."""
        analysis = {}
        
        # Score distributions
        scores = {
            'overall': [r.overall_score for r in results],
            'completeness': [r.completeness_score for r in results],
            'consistency': [r.consistency_score for r in results],
            'validity': [r.validity_score for r in results],
            'accuracy': [r.accuracy_score for r in results]
        }
        
        for score_type, score_list in scores.items():
            analysis[f'{score_type}_distribution'] = {
                'mean': float(np.mean(score_list)),
                'std': float(np.std(score_list)),
                'min': float(np.min(score_list)),
                'max': float(np.max(score_list)),
                'median': float(np.median(score_list)),
                'q25': float(np.percentile(score_list, 25)),
                'q75': float(np.percentile(score_list, 75))
            }
        
        # Quality metrics
        analysis['quality_metrics'] = {
            'total_samples': sum(r.total_samples for r in results),
            'average_missing_data_ratio': float(np.mean([r.missing_data_ratio for r in results])),
            'average_outlier_ratio': float(np.mean([r.outlier_ratio for r in results])),
            'average_duplicate_ratio': float(np.mean([r.duplicate_ratio for r in results])),
            'total_anomalies': sum(len(r.anomaly_indices) for r in results)
        }
        
        return analysis
    
    def _generate_batch_recommendations(self, 
                                      stats: QualityStats, 
                                      results: Optional[List[QualityResult]] = None) -> List[str]:
        """Generate recommendations based on batch quality assessment."""
        recommendations = []
        
        # Overall quality recommendations
        if stats.overall_quality_score < 0.5:
            recommendations.append("Overall data quality is poor - consider comprehensive data cleaning")
        elif stats.overall_quality_score < 0.7:
            recommendations.append("Data quality needs improvement - apply targeted cleaning techniques")
        
        # Quality distribution recommendations
        critical_ratio = stats.quality_distribution.get(QualityLevel.CRITICAL, 0) / stats.total_datasets
        if critical_ratio > 0.1:
            recommendations.append(f"High proportion of critical quality data ({critical_ratio:.1%}) - review data collection process")
        
        poor_ratio = stats.quality_distribution.get(QualityLevel.POOR, 0) / stats.total_datasets
        if poor_ratio > 0.2:
            recommendations.append(f"Many datasets have poor quality ({poor_ratio:.1%}) - implement quality gates")
        
        # Issue-specific recommendations
        if stats.common_issues:
            most_common = max(stats.common_issues.items(), key=lambda x: x[1])
            if most_common[1] > stats.total_datasets * 0.3:
                recommendations.append(f"Address most common issue: {most_common[0]} (affects {most_common[1]} datasets)")
        
        # Component-specific recommendations
        if 'completeness' in stats.average_scores and stats.average_scores['completeness'] < 0.7:
            recommendations.append("Improve data completeness by handling missing values")
        
        if 'consistency' in stats.average_scores and stats.average_scores['consistency'] < 0.7:
            recommendations.append("Improve data consistency through standardization")
        
        if 'validity' in stats.average_scores and stats.average_scores['validity'] < 0.7:
            recommendations.append("Improve data validity by cleaning invalid values")
        
        if 'accuracy' in stats.average_scores and stats.average_scores['accuracy'] < 0.7:
            recommendations.append("Improve data accuracy through better preprocessing")
        
        return recommendations
    
    def create_quality_dashboard(self, 
                               results: List[QualityResult], 
                               output_path: Optional[Path] = None) -> Optional[Path]:
        """
        Create a visual quality dashboard.
        
        Args:
            results: List of quality results
            output_path: Optional path to save dashboard
            
        Returns:
            Path to saved dashboard or None if visualization not available
        """
        if not ANALYSIS_LIBS_AVAILABLE:
            logger.warning("Visualization libraries not available")
            return None
        
        try:
            # Create figure with subplots
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle('Data Quality Dashboard', fontsize=16)
            
            # Overall score distribution
            overall_scores = [r.overall_score for r in results]
            axes[0, 0].hist(overall_scores, bins=20, alpha=0.7, color='skyblue')
            axes[0, 0].set_title('Overall Quality Score Distribution')
            axes[0, 0].set_xlabel('Quality Score')
            axes[0, 0].set_ylabel('Frequency')
            
            # Quality level distribution
            quality_levels = [r.quality_level.value for r in results]
            level_counts = pd.Series(quality_levels).value_counts()
            axes[0, 1].pie(level_counts.values, labels=level_counts.index, autopct='%1.1f%%')
            axes[0, 1].set_title('Quality Level Distribution')
            
            # Component scores comparison
            component_scores = {
                'Completeness': [r.completeness_score for r in results],
                'Consistency': [r.consistency_score for r in results],
                'Validity': [r.validity_score for r in results],
                'Accuracy': [r.accuracy_score for r in results]
            }
            
            box_data = [scores for scores in component_scores.values()]
            axes[0, 2].boxplot(box_data, labels=component_scores.keys())
            axes[0, 2].set_title('Component Scores Distribution')
            axes[0, 2].tick_params(axis='x', rotation=45)
            
            # Missing data ratio
            missing_ratios = [r.missing_data_ratio for r in results if r.missing_data_ratio > 0]
            if missing_ratios:
                axes[1, 0].hist(missing_ratios, bins=15, alpha=0.7, color='orange')
                axes[1, 0].set_title('Missing Data Ratio Distribution')
                axes[1, 0].set_xlabel('Missing Data Ratio')
                axes[1, 0].set_ylabel('Frequency')
            else:
                axes[1, 0].text(0.5, 0.5, 'No Missing Data', ha='center', va='center', transform=axes[1, 0].transAxes)
                axes[1, 0].set_title('Missing Data Ratio Distribution')
            
            # Outlier ratio
            outlier_ratios = [r.outlier_ratio for r in results if r.outlier_ratio > 0]
            if outlier_ratios:
                axes[1, 1].hist(outlier_ratios, bins=15, alpha=0.7, color='red')
                axes[1, 1].set_title('Outlier Ratio Distribution')
                axes[1, 1].set_xlabel('Outlier Ratio')
                axes[1, 1].set_ylabel('Frequency')
            else:
                axes[1, 1].text(0.5, 0.5, 'No Outliers Detected', ha='center', va='center', transform=axes[1, 1].transAxes)
                axes[1, 1].set_title('Outlier Ratio Distribution')
            
            # Processing time
            processing_times = [r.processing_time for r in results]
            axes[1, 2].hist(processing_times, bins=15, alpha=0.7, color='green')
            axes[1, 2].set_title('Processing Time Distribution')
            axes[1, 2].set_xlabel('Processing Time (s)')
            axes[1, 2].set_ylabel('Frequency')
            
            plt.tight_layout()
            
            if output_path:
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                logger.info(f"Quality dashboard saved to {output_path}")
                return output_path
            else:
                plt.show()
                return None
                
        except Exception as e:
            logger.error(f"Failed to create quality dashboard: {e}")
            return None


# Convenience functions
def check_data_quality(data_items: List[Union[Path, np.ndarray]], 
                      config: Optional[QualityConfig] = None) -> Tuple[List[QualityResult], QualityStats]:
    """
    Convenience function to check quality of multiple data items.
    
    Args:
        data_items: List of data items to check
        config: Optional QualityConfig for customization
        
    Returns:
        Tuple of (quality results, quality statistics)
    """
    checker = DataQualityChecker(config)
    return checker.batch_check_quality(data_items)


def create_quality_checker(data_type: str = 'mixed',
                         missing_threshold: float = 0.05,
                         outlier_threshold: float = 0.1,
                         **kwargs) -> DataQualityChecker:
    """
    Factory function to create a DataQualityChecker with common configurations.
    
    Args:
        data_type: Type of data ('images', 'features', 'processed_data', 'mixed')
        missing_threshold: Threshold for missing data ratio
        outlier_threshold: Threshold for outlier ratio
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured DataQualityChecker instance
    """
    config = QualityConfig(
        data_type=DataType(data_type),
        missing_data_threshold=missing_threshold,
        outlier_threshold=outlier_threshold,
        **kwargs
    )
    
    return DataQualityChecker(config)