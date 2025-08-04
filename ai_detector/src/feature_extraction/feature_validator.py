"""
Feature validation module for AI detection pipeline.

This module provides comprehensive feature validation capabilities including
statistical validation, outlier detection, quality assessment, and normalization
utilities for both deep learning and forensic features.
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
    from scipy import stats
    from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.covariance import EllipticEnvelope
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available. Some validation features will be limited.")

from ..core.base_classes import FeatureResult
from ..core.exceptions import FeatureExtractionError
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)


class ValidationLevel(Enum):
    """Validation strictness levels."""
    BASIC = "basic"
    STANDARD = "standard"
    STRICT = "strict"


class ScalingMethod(Enum):
    """Feature scaling methods."""
    STANDARD = "standard"  # Z-score normalization
    ROBUST = "robust"      # Median and IQR
    MINMAX = "minmax"      # Min-max scaling
    NONE = "none"          # No scaling


@dataclass
class ValidationConfig:
    """Configuration for feature validation."""
    validation_level: ValidationLevel = ValidationLevel.STANDARD
    scaling_method: ScalingMethod = ScalingMethod.ROBUST
    
    # Basic validation parameters
    check_nan_inf: bool = True
    check_zero_variance: bool = True
    check_constant_features: bool = True
    
    # Statistical validation parameters
    min_variance_threshold: float = 1e-6
    max_correlation_threshold: float = 0.95
    outlier_detection_method: str = 'isolation_forest'  # 'isolation_forest', 'elliptic_envelope', 'zscore'
    outlier_contamination: float = 0.1
    
    # Quality assessment parameters
    min_feature_count: int = 1
    max_feature_count: int = 10000
    feature_range_check: bool = True
    distribution_check: bool = True
    
    # Normalization parameters
    robust_scaling_quantiles: Tuple[float, float] = (25.0, 75.0)
    clip_outliers: bool = False
    outlier_clip_quantiles: Tuple[float, float] = (1.0, 99.0)
    
    def __post_init__(self):
        """Validate configuration parameters."""
        if not 0 < self.outlier_contamination < 0.5:
            raise ValueError("Outlier contamination must be between 0 and 0.5")
        
        if self.min_feature_count <= 0:
            raise ValueError("Minimum feature count must be positive")
        
        if self.max_feature_count <= self.min_feature_count:
            raise ValueError("Maximum feature count must be greater than minimum")


@dataclass
class ValidationResult:
    """Result of feature validation operation."""
    is_valid: bool = False
    original_features: Optional[np.ndarray] = None
    validated_features: Optional[np.ndarray] = None
    feature_names: Optional[List[str]] = None
    validation_issues: List[str] = field(default_factory=list)
    quality_score: float = 0.0
    outlier_indices: List[int] = field(default_factory=list)
    removed_features: List[int] = field(default_factory=list)
    scaling_applied: bool = False
    processing_time: float = 0.0
    
    @property
    def feature_reduction_ratio(self) -> float:
        """Calculate the ratio of features removed."""
        if self.original_features is None:
            return 0.0
        original_count = self.original_features.shape[-1] if len(self.original_features.shape) > 1 else len(self.original_features)
        removed_count = len(self.removed_features)
        return removed_count / original_count if original_count > 0 else 0.0


@dataclass
class ValidationStats:
    """Statistics from batch feature validation."""
    total_feature_sets: int = 0
    valid_feature_sets: int = 0
    invalid_feature_sets: int = 0
    total_processing_time: float = 0.0
    average_quality_score: float = 0.0
    common_issues: Dict[str, int] = field(default_factory=dict)
    feature_statistics: Dict[str, float] = field(default_factory=dict)
    outlier_statistics: Dict[str, int] = field(default_factory=dict)
    
    @property
    def validation_success_rate(self) -> float:
        """Calculate validation success rate."""
        return (self.valid_feature_sets / self.total_feature_sets * 100) if self.total_feature_sets > 0 else 0.0


class FeatureValidator:
    """
    Comprehensive feature validator with statistical analysis and quality assessment.
    
    Features:
    - Statistical validation (NaN, infinity, variance checks)
    - Outlier detection using multiple methods
    - Feature quality scoring and assessment
    - Correlation analysis and redundancy detection
    - Multiple scaling and normalization methods
    - Batch validation with comprehensive statistics
    - Feature selection and dimensionality reduction
    - Comprehensive reporting and visualization
    """
    
    def __init__(self, config: Optional[ValidationConfig] = None):
        """
        Initialize FeatureValidator with configuration.
        
        Args:
            config: ValidationConfig object with validation parameters
        """
        self.config = config or ValidationConfig()
        self.scaler = None
        self.outlier_detector = None
        self.feature_statistics = {}
        
        if not SKLEARN_AVAILABLE and self.config.validation_level != ValidationLevel.BASIC:
            logger.warning("scikit-learn not available. Using basic validation only.")
            self.config.validation_level = ValidationLevel.BASIC
        
        logger.info(f"FeatureValidator initialized with level: {self.config.validation_level.value}")
    
    def validate_features(self, 
                         features: Union[np.ndarray, List[float]], 
                         feature_names: Optional[List[str]] = None) -> ValidationResult:
        """
        Validate a single feature vector or matrix.
        
        Args:
            features: Feature array (1D or 2D)
            feature_names: Optional list of feature names
            
        Returns:
            ValidationResult with validation details
        """
        start_time = time.time()
        
        # Convert to numpy array
        if not isinstance(features, np.ndarray):
            features = np.array(features)
        
        # Ensure 2D array (samples x features)
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        result = ValidationResult(
            original_features=features.copy(),
            feature_names=feature_names or [f"feature_{i}" for i in range(features.shape[1])]
        )
        
        try:
            # Basic validation
            validated_features = self._basic_validation(features, result)
            if validated_features is None:
                result.is_valid = False
                return result
            
            # Statistical validation based on level
            if self.config.validation_level in [ValidationLevel.STANDARD, ValidationLevel.STRICT]:
                validated_features = self._statistical_validation(validated_features, result)
                if validated_features is None:
                    result.is_valid = False
                    return result
            
            # Advanced validation for strict level
            if self.config.validation_level == ValidationLevel.STRICT:
                validated_features = self._advanced_validation(validated_features, result)
                if validated_features is None:
                    result.is_valid = False
                    return result
            
            # Apply scaling if requested
            if self.config.scaling_method != ScalingMethod.NONE:
                validated_features = self._apply_scaling(validated_features, result)
            
            # Calculate quality score
            result.quality_score = self._calculate_quality_score(validated_features, result)
            
            # Final validation
            result.validated_features = validated_features
            result.is_valid = len(result.validation_issues) == 0 or result.quality_score > 0.5
            
        except Exception as e:
            result.validation_issues.append(f"Validation error: {str(e)}")
            result.is_valid = False
            logger.error(f"Feature validation failed: {e}", exc_info=True)
        
        finally:
            result.processing_time = time.time() - start_time
        
        return result
    
    def _basic_validation(self, features: np.ndarray, result: ValidationResult) -> Optional[np.ndarray]:
        """
        Perform basic feature validation.
        
        Args:
            features: Feature array
            result: ValidationResult to update
            
        Returns:
            Validated features or None if validation fails
        """
        # Check for NaN and infinite values
        if self.config.check_nan_inf:
            nan_mask = ~np.isfinite(features)
            if np.any(nan_mask):
                nan_count = np.sum(nan_mask)
                result.validation_issues.append(f"Found {nan_count} NaN/infinite values")
                
                # Replace with median values
                for col in range(features.shape[1]):
                    col_data = features[:, col]
                    if np.any(~np.isfinite(col_data)):
                        finite_values = col_data[np.isfinite(col_data)]
                        if len(finite_values) > 0:
                            median_val = np.median(finite_values)
                            features[~np.isfinite(col_data), col] = median_val
                        else:
                            features[:, col] = 0.0
        
        # Check feature count
        n_features = features.shape[1]
        if n_features < self.config.min_feature_count:
            result.validation_issues.append(f"Too few features: {n_features} < {self.config.min_feature_count}")
            return None
        
        if n_features > self.config.max_feature_count:
            result.validation_issues.append(f"Too many features: {n_features} > {self.config.max_feature_count}")
            # Truncate features
            features = features[:, :self.config.max_feature_count]
            result.feature_names = result.feature_names[:self.config.max_feature_count]
        
        # Check for zero variance features
        if self.config.check_zero_variance:
            variances = np.var(features, axis=0)
            zero_var_mask = variances < self.config.min_variance_threshold
            
            if np.any(zero_var_mask):
                zero_var_indices = np.where(zero_var_mask)[0]
                result.validation_issues.append(f"Found {len(zero_var_indices)} zero-variance features")
                result.removed_features.extend(zero_var_indices.tolist())
                
                # Remove zero variance features
                features = features[:, ~zero_var_mask]
                result.feature_names = [name for i, name in enumerate(result.feature_names) if not zero_var_mask[i]]
        
        # Check for constant features
        if self.config.check_constant_features:
            for col in range(features.shape[1]):
                col_data = features[:, col]
                if len(np.unique(col_data)) == 1:
                    result.validation_issues.append(f"Constant feature found: {result.feature_names[col]}")
        
        return features
    
    def _statistical_validation(self, features: np.ndarray, result: ValidationResult) -> Optional[np.ndarray]:
        """
        Perform statistical validation of features.
        
        Args:
            features: Feature array
            result: ValidationResult to update
            
        Returns:
            Validated features or None if validation fails
        """
        if not SKLEARN_AVAILABLE:
            return features
        
        try:
            # Correlation analysis
            if features.shape[1] > 1:
                correlation_matrix = np.corrcoef(features.T)
                
                # Find highly correlated features
                high_corr_pairs = []
                for i in range(correlation_matrix.shape[0]):
                    for j in range(i + 1, correlation_matrix.shape[1]):
                        if abs(correlation_matrix[i, j]) > self.config.max_correlation_threshold:
                            high_corr_pairs.append((i, j, correlation_matrix[i, j]))
                
                if high_corr_pairs:
                    result.validation_issues.append(f"Found {len(high_corr_pairs)} highly correlated feature pairs")
                    
                    # Remove redundant features (keep first of each pair)
                    features_to_remove = set()
                    for i, j, corr in high_corr_pairs:
                        features_to_remove.add(j)  # Remove second feature
                    
                    if features_to_remove:
                        keep_mask = np.ones(features.shape[1], dtype=bool)
                        keep_mask[list(features_to_remove)] = False
                        
                        features = features[:, keep_mask]
                        result.feature_names = [name for i, name in enumerate(result.feature_names) if keep_mask[i]]
                        result.removed_features.extend(list(features_to_remove))
            
            # Outlier detection
            outlier_indices = self._detect_outliers(features)
            if len(outlier_indices) > 0:
                result.outlier_indices = outlier_indices
                result.validation_issues.append(f"Detected {len(outlier_indices)} outlier samples")
            
            return features
            
        except Exception as e:
            logger.warning(f"Statistical validation failed: {e}")
            return features
    
    def _advanced_validation(self, features: np.ndarray, result: ValidationResult) -> Optional[np.ndarray]:
        """
        Perform advanced validation including distribution analysis.
        
        Args:
            features: Feature array
            result: ValidationResult to update
            
        Returns:
            Validated features or None if validation fails
        """
        if not SKLEARN_AVAILABLE:
            return features
        
        try:
            # Distribution analysis
            if self.config.distribution_check:
                for col in range(features.shape[1]):
                    col_data = features[:, col]
                    
                    # Check for extreme skewness
                    skewness = stats.skew(col_data)
                    if abs(skewness) > 3:
                        result.validation_issues.append(f"High skewness in feature {result.feature_names[col]}: {skewness:.2f}")
                    
                    # Check for extreme kurtosis
                    kurt = stats.kurtosis(col_data)
                    if abs(kurt) > 10:
                        result.validation_issues.append(f"High kurtosis in feature {result.feature_names[col]}: {kurt:.2f}")
            
            # Feature range validation
            if self.config.feature_range_check:
                for col in range(features.shape[1]):
                    col_data = features[:, col]
                    data_range = np.ptp(col_data)  # Peak-to-peak range
                    
                    if data_range == 0:
                        result.validation_issues.append(f"Zero range in feature {result.feature_names[col]}")
                    elif data_range > 1e6:
                        result.validation_issues.append(f"Very large range in feature {result.feature_names[col]}: {data_range:.2e}")
            
            return features
            
        except Exception as e:
            logger.warning(f"Advanced validation failed: {e}")
            return features
    
    def _detect_outliers(self, features: np.ndarray) -> List[int]:
        """
        Detect outliers in feature data.
        
        Args:
            features: Feature array
            
        Returns:
            List of outlier sample indices
        """
        if not SKLEARN_AVAILABLE or features.shape[0] < 3:
            return []
        
        try:
            if self.config.outlier_detection_method == 'isolation_forest':
                detector = IsolationForest(
                    contamination=self.config.outlier_contamination,
                    random_state=42
                )
                outlier_labels = detector.fit_predict(features)
                return np.where(outlier_labels == -1)[0].tolist()
                
            elif self.config.outlier_detection_method == 'elliptic_envelope':
                detector = EllipticEnvelope(
                    contamination=self.config.outlier_contamination,
                    random_state=42
                )
                outlier_labels = detector.fit_predict(features)
                return np.where(outlier_labels == -1)[0].tolist()
                
            elif self.config.outlier_detection_method == 'zscore':
                # Z-score based outlier detection
                z_scores = np.abs(stats.zscore(features, axis=0))
                outlier_mask = np.any(z_scores > 3, axis=1)
                return np.where(outlier_mask)[0].tolist()
            
        except Exception as e:
            logger.warning(f"Outlier detection failed: {e}")
        
        return []
    
    def _apply_scaling(self, features: np.ndarray, result: ValidationResult) -> np.ndarray:
        """
        Apply feature scaling/normalization.
        
        Args:
            features: Feature array
            result: ValidationResult to update
            
        Returns:
            Scaled features
        """
        try:
            if self.config.scaling_method == ScalingMethod.STANDARD:
                if SKLEARN_AVAILABLE:
                    scaler = StandardScaler()
                    scaled_features = scaler.fit_transform(features)
                else:
                    # Manual standard scaling
                    scaled_features = (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-8)
                
            elif self.config.scaling_method == ScalingMethod.ROBUST:
                if SKLEARN_AVAILABLE:
                    scaler = RobustScaler(quantile_range=self.config.robust_scaling_quantiles)
                    scaled_features = scaler.fit_transform(features)
                else:
                    # Manual robust scaling
                    q25, q75 = np.percentile(features, self.config.robust_scaling_quantiles, axis=0)
                    iqr = q75 - q25
                    median = np.median(features, axis=0)
                    scaled_features = (features - median) / (iqr + 1e-8)
                
            elif self.config.scaling_method == ScalingMethod.MINMAX:
                if SKLEARN_AVAILABLE:
                    scaler = MinMaxScaler()
                    scaled_features = scaler.fit_transform(features)
                else:
                    # Manual min-max scaling
                    min_vals = np.min(features, axis=0)
                    max_vals = np.max(features, axis=0)
                    scaled_features = (features - min_vals) / (max_vals - min_vals + 1e-8)
            
            else:
                scaled_features = features
            
            # Clip outliers if requested
            if self.config.clip_outliers:
                q_low, q_high = self.config.outlier_clip_quantiles
                low_vals = np.percentile(scaled_features, q_low, axis=0)
                high_vals = np.percentile(scaled_features, q_high, axis=0)
                scaled_features = np.clip(scaled_features, low_vals, high_vals)
            
            result.scaling_applied = True
            return scaled_features
            
        except Exception as e:
            logger.warning(f"Feature scaling failed: {e}")
            return features
    
    def _calculate_quality_score(self, features: np.ndarray, result: ValidationResult) -> float:
        """
        Calculate overall feature quality score.
        
        Args:
            features: Feature array
            result: ValidationResult object
            
        Returns:
            Quality score between 0 and 1
        """
        try:
            score = 1.0
            
            # Penalize for validation issues
            issue_penalty = len(result.validation_issues) * 0.1
            score -= min(issue_penalty, 0.5)
            
            # Penalize for removed features
            removal_penalty = result.feature_reduction_ratio * 0.3
            score -= removal_penalty
            
            # Penalize for outliers
            if len(result.outlier_indices) > 0:
                outlier_ratio = len(result.outlier_indices) / features.shape[0]
                outlier_penalty = outlier_ratio * 0.2
                score -= outlier_penalty
            
            # Bonus for good statistical properties
            if features.shape[1] > 1:
                # Check feature variance distribution
                variances = np.var(features, axis=0)
                var_cv = np.std(variances) / (np.mean(variances) + 1e-8)
                if var_cv < 2.0:  # Reasonable variance distribution
                    score += 0.1
            
            return max(0.0, min(1.0, score))
            
        except Exception as e:
            logger.warning(f"Quality score calculation failed: {e}")
            return 0.5
    
    def batch_validate(self, 
                      feature_results: List[FeatureResult], 
                      show_progress: bool = True) -> Tuple[List[ValidationResult], ValidationStats]:
        """
        Validate multiple feature sets in batch.
        
        Args:
            feature_results: List of FeatureResult objects
            show_progress: Whether to show progress updates
            
        Returns:
            Tuple of (validation results, validation statistics)
        """
        start_time = time.time()
        
        logger.info(f"Starting batch feature validation for {len(feature_results)} feature sets")
        
        validation_results = []
        stats = ValidationStats(total_feature_sets=len(feature_results))
        
        for i, feature_result in enumerate(feature_results):
            if feature_result.features is not None:
                validation_result = self.validate_features(
                    feature_result.features, 
                    feature_result.feature_names
                )
                validation_results.append(validation_result)
                
                # Update statistics
                if validation_result.is_valid:
                    stats.valid_feature_sets += 1
                else:
                    stats.invalid_feature_sets += 1
                
                # Track common issues
                for issue in validation_result.validation_issues:
                    issue_type = issue.split(':')[0] if ':' in issue else issue
                    stats.common_issues[issue_type] = stats.common_issues.get(issue_type, 0) + 1
                
                # Update quality score average
                stats.average_quality_score += validation_result.quality_score
                
            else:
                # Create invalid result for missing features
                invalid_result = ValidationResult(
                    is_valid=False,
                    validation_issues=["No features provided"]
                )
                validation_results.append(invalid_result)
                stats.invalid_feature_sets += 1
            
            if show_progress and (i + 1) % 100 == 0:
                logger.info(f"Validated {i + 1}/{len(feature_results)} feature sets "
                           f"({(i + 1)/len(feature_results)*100:.1f}%)")
        
        # Finalize statistics
        stats.total_processing_time = time.time() - start_time
        if stats.total_feature_sets > 0:
            stats.average_quality_score /= stats.total_feature_sets
        
        logger.info(f"Batch validation completed: {stats.valid_feature_sets}/{stats.total_feature_sets} valid "
                   f"({stats.validation_success_rate:.1f}%) in {stats.total_processing_time:.2f}s")
        
        return validation_results, stats 
   
    def validate_feature_compatibility(self, 
                                     feature_results1: List[FeatureResult], 
                                     feature_results2: List[FeatureResult]) -> Dict[str, Any]:
        """
        Validate compatibility between two sets of feature results.
        
        Args:
            feature_results1: First set of feature results
            feature_results2: Second set of feature results
            
        Returns:
            Dictionary with compatibility analysis
        """
        compatibility = {
            'compatible': True,
            'issues': [],
            'dimension_match': True,
            'name_match': True,
            'distribution_similarity': 0.0
        }
        
        try:
            # Check if both sets have features
            valid_results1 = [r for r in feature_results1 if r.features is not None]
            valid_results2 = [r for r in feature_results2 if r.features is not None]
            
            if not valid_results1 or not valid_results2:
                compatibility['compatible'] = False
                compatibility['issues'].append("One or both feature sets are empty")
                return compatibility
            
            # Check dimension compatibility
            dim1 = len(valid_results1[0].features)
            dim2 = len(valid_results2[0].features)
            
            if dim1 != dim2:
                compatibility['dimension_match'] = False
                compatibility['compatible'] = False
                compatibility['issues'].append(f"Dimension mismatch: {dim1} vs {dim2}")
            
            # Check feature name compatibility
            names1 = valid_results1[0].feature_names
            names2 = valid_results2[0].feature_names
            
            if names1 and names2:
                if names1 != names2:
                    compatibility['name_match'] = False
                    compatibility['issues'].append("Feature names don't match")
            
            # Statistical compatibility check
            if compatibility['dimension_match']:
                features1 = np.array([r.features for r in valid_results1])
                features2 = np.array([r.features for r in valid_results2])
                
                # Compare distributions using KS test
                if SKLEARN_AVAILABLE:
                    ks_statistics = []
                    for i in range(min(dim1, dim2)):
                        try:
                            ks_stat, p_value = stats.ks_2samp(features1[:, i], features2[:, i])
                            ks_statistics.append(ks_stat)
                        except:
                            continue
                    
                    if ks_statistics:
                        compatibility['distribution_similarity'] = 1.0 - np.mean(ks_statistics)
                        
                        if np.mean(ks_statistics) > 0.5:
                            compatibility['issues'].append("Significant distribution differences detected")
            
        except Exception as e:
            compatibility['compatible'] = False
            compatibility['issues'].append(f"Compatibility check failed: {str(e)}")
            logger.error(f"Feature compatibility check failed: {e}")
        
        return compatibility
    
    def generate_validation_report(self, 
                                 stats: ValidationStats, 
                                 output_path: Optional[Path] = None) -> Dict:
        """
        Generate comprehensive validation report.
        
        Args:
            stats: ValidationStats from batch validation
            output_path: Optional path to save report as JSON
            
        Returns:
            Dictionary containing the validation report
        """
        report = {
            'summary': {
                'total_feature_sets': stats.total_feature_sets,
                'valid_feature_sets': stats.valid_feature_sets,
                'invalid_feature_sets': stats.invalid_feature_sets,
                'validation_success_rate': f"{stats.validation_success_rate:.2f}%",
                'average_quality_score': f"{stats.average_quality_score:.3f}",
                'total_processing_time': f"{stats.total_processing_time:.2f}s"
            },
            'validation_configuration': {
                'validation_level': self.config.validation_level.value,
                'scaling_method': self.config.scaling_method.value,
                'outlier_detection_method': self.config.outlier_detection_method,
                'outlier_contamination': self.config.outlier_contamination,
                'min_variance_threshold': self.config.min_variance_threshold,
                'max_correlation_threshold': self.config.max_correlation_threshold
            },
            'issue_analysis': {
                'common_issues': dict(stats.common_issues),
                'total_issues': sum(stats.common_issues.values()),
                'most_common_issue': max(stats.common_issues.items(), key=lambda x: x[1])[0] if stats.common_issues else None
            },
            'quality_metrics': {
                'average_quality_score': stats.average_quality_score,
                'quality_distribution': self._analyze_quality_distribution(stats)
            }
        }
        
        if output_path:
            import json
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Validation report saved to {output_path}")
        
        return report
    
    def _analyze_quality_distribution(self, stats: ValidationStats) -> Dict[str, int]:
        """Analyze distribution of quality scores."""
        # This would be populated during batch validation
        # For now, return a placeholder
        return {
            'excellent (>0.9)': 0,
            'good (0.7-0.9)': 0,
            'fair (0.5-0.7)': 0,
            'poor (<0.5)': 0
        }
    
    def recommend_improvements(self, validation_results: List[ValidationResult]) -> List[str]:
        """
        Recommend improvements based on validation results.
        
        Args:
            validation_results: List of validation results
            
        Returns:
            List of improvement recommendations
        """
        recommendations = []
        
        # Analyze common issues
        all_issues = []
        for result in validation_results:
            all_issues.extend(result.validation_issues)
        
        issue_counts = {}
        for issue in all_issues:
            issue_type = issue.split(':')[0] if ':' in issue else issue
            issue_counts[issue_type] = issue_counts.get(issue_type, 0) + 1
        
        # Generate recommendations based on common issues
        if 'Found' in str(issue_counts) and 'NaN' in str(issue_counts):
            recommendations.append("Consider improving data preprocessing to handle missing values")
        
        if 'zero-variance' in str(issue_counts):
            recommendations.append("Remove constant features during feature extraction")
        
        if 'highly correlated' in str(issue_counts):
            recommendations.append("Apply feature selection to reduce redundancy")
        
        if 'outlier' in str(issue_counts):
            recommendations.append("Consider outlier removal or robust scaling methods")
        
        # Quality-based recommendations
        avg_quality = np.mean([r.quality_score for r in validation_results])
        if avg_quality < 0.5:
            recommendations.append("Overall feature quality is low - review feature extraction process")
        elif avg_quality < 0.7:
            recommendations.append("Consider feature engineering to improve quality")
        
        # Scaling recommendations
        if not any(r.scaling_applied for r in validation_results):
            recommendations.append("Consider applying feature scaling for better model performance")
        
        return recommendations
    
    def create_feature_summary(self, validation_results: List[ValidationResult]) -> Dict[str, Any]:
        """
        Create a summary of validated features.
        
        Args:
            validation_results: List of validation results
            
        Returns:
            Dictionary with feature summary
        """
        valid_results = [r for r in validation_results if r.is_valid and r.validated_features is not None]
        
        if not valid_results:
            return {'error': 'No valid features found'}
        
        # Combine all features
        all_features = np.vstack([r.validated_features for r in valid_results])
        
        summary = {
            'total_samples': len(valid_results),
            'feature_dimensions': all_features.shape[1],
            'feature_statistics': {
                'mean': np.mean(all_features, axis=0).tolist(),
                'std': np.std(all_features, axis=0).tolist(),
                'min': np.min(all_features, axis=0).tolist(),
                'max': np.max(all_features, axis=0).tolist()
            },
            'quality_metrics': {
                'average_quality_score': np.mean([r.quality_score for r in valid_results]),
                'quality_std': np.std([r.quality_score for r in valid_results]),
                'min_quality': np.min([r.quality_score for r in valid_results]),
                'max_quality': np.max([r.quality_score for r in valid_results])
            },
            'validation_summary': {
                'total_issues': sum(len(r.validation_issues) for r in valid_results),
                'total_outliers': sum(len(r.outlier_indices) for r in valid_results),
                'total_removed_features': sum(len(r.removed_features) for r in valid_results)
            }
        }
        
        # Add feature names if available
        if valid_results[0].feature_names:
            summary['feature_names'] = valid_results[0].feature_names
        
        return summary


# Convenience functions
def validate_feature_results(feature_results: List[FeatureResult],
                           config: Optional[ValidationConfig] = None) -> Tuple[List[ValidationResult], ValidationStats]:
    """
    Convenience function to validate a list of feature results.
    
    Args:
        feature_results: List of FeatureResult objects
        config: Optional ValidationConfig for customization
        
    Returns:
        Tuple of (validation results, validation statistics)
    """
    validator = FeatureValidator(config)
    return validator.batch_validate(feature_results)


def create_feature_validator(validation_level: str = 'standard',
                           scaling_method: str = 'robust',
                           outlier_detection: str = 'isolation_forest',
                           **kwargs) -> FeatureValidator:
    """
    Factory function to create a FeatureValidator with common configurations.
    
    Args:
        validation_level: Validation strictness ('basic', 'standard', 'strict')
        scaling_method: Scaling method ('standard', 'robust', 'minmax', 'none')
        outlier_detection: Outlier detection method
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured FeatureValidator instance
    """
    config = ValidationConfig(
        validation_level=ValidationLevel(validation_level),
        scaling_method=ScalingMethod(scaling_method),
        outlier_detection_method=outlier_detection,
        **kwargs
    )
    
    return FeatureValidator(config)


def quick_feature_validation(features: Union[np.ndarray, List[float]], 
                            feature_names: Optional[List[str]] = None) -> bool:
    """
    Quick validation check for features.
    
    Args:
        features: Feature array or list
        feature_names: Optional feature names
        
    Returns:
        True if features pass basic validation, False otherwise
    """
    try:
        validator = FeatureValidator(ValidationConfig(validation_level=ValidationLevel.BASIC))
        result = validator.validate_features(features, feature_names)
        return result.is_valid
    except Exception:
        return False