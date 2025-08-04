"""
Base classes and interfaces for the AI Detection Pipeline.

This module defines abstract base classes and common interfaces
used throughout the pipeline to ensure consistency and extensibility.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union
import numpy as np
from datetime import datetime


@dataclass
class ValidationResult:
    """Result of validation operations."""
    is_valid: bool
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    processing_time: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ProcessingResult:
    """Result of processing operations."""
    success: bool
    input_path: Optional[Path] = None
    output_path: Optional[Path] = None
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    processing_time: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class FeatureResult:
    """Result of feature extraction operations."""
    success: bool
    features: Optional[np.ndarray] = None
    feature_names: Optional[List[str]] = None
    feature_metadata: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    processing_time: float = 0.0
    image_path: Optional[Path] = None
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class QualityResult:
    """Result of quality assessment operations."""
    quality_score: float  # 0.0 to 1.0
    passed: bool
    issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class PerformanceMetrics:
    """Performance metrics for operations."""
    total_items: int = 0
    processed_items: int = 0
    failed_items: int = 0
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    processing_rate: float = 0.0  # items per second
    memory_usage_mb: float = 0.0
    cpu_usage_percent: float = 0.0
    
    @property
    def success_rate(self) -> float:
        """Calculate success rate as percentage."""
        if self.total_items == 0:
            return 0.0
        return (self.processed_items / self.total_items) * 100.0
    
    @property
    def elapsed_time(self) -> float:
        """Calculate elapsed time in seconds."""
        if self.start_time is None:
            return 0.0
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()


class BaseValidator(ABC):
    """Abstract base class for validators."""
    
    @abstractmethod
    def validate(self, item: Any) -> ValidationResult:
        """Validate a single item."""
        pass
    
    def batch_validate(self, items: List[Any]) -> List[ValidationResult]:
        """Validate multiple items."""
        return [self.validate(item) for item in items]


class BaseProcessor(ABC):
    """Abstract base class for processors."""
    
    @abstractmethod
    def process(self, input_item: Any) -> ProcessingResult:
        """Process a single item."""
        pass
    
    def batch_process(self, input_items: List[Any]) -> List[ProcessingResult]:
        """Process multiple items."""
        return [self.process(item) for item in input_items]


class BaseFeatureExtractor(ABC):
    """Abstract base class for feature extractors."""
    
    @abstractmethod
    def extract_features(self, image_path: Path) -> FeatureResult:
        """Extract features from a single image."""
        pass
    
    @abstractmethod
    def get_feature_names(self) -> List[str]:
        """Get names of extracted features."""
        pass
    
    @abstractmethod
    def get_feature_dimension(self) -> int:
        """Get dimension of extracted features."""
        pass
    
    def batch_extract(self, image_paths: List[Path]) -> List[FeatureResult]:
        """Extract features from multiple images."""
        return [self.extract_features(path) for path in image_paths]
    
    def validate_features(self, features: np.ndarray) -> ValidationResult:
        """Validate extracted features."""
        issues = []
        warnings = []
        
        # Check for NaN values
        if np.isnan(features).any():
            issues.append("Features contain NaN values")
        
        # Check for infinite values
        if np.isinf(features).any():
            issues.append("Features contain infinite values")
        
        # Check for all-zero features
        if np.all(features == 0):
            warnings.append("All features are zero")
        
        # Check for constant features
        if np.std(features) == 0:
            warnings.append("Features have zero variance")
        
        return ValidationResult(
            is_valid=len(issues) == 0,
            error_message="; ".join(issues) if issues else None,
            warnings=warnings,
            metadata={
                "feature_shape": features.shape,
                "feature_mean": float(np.mean(features)),
                "feature_std": float(np.std(features)),
                "feature_min": float(np.min(features)),
                "feature_max": float(np.max(features))
            }
        )


class BaseQualityChecker(ABC):
    """Abstract base class for quality checkers."""
    
    @abstractmethod
    def check_quality(self, item: Any) -> QualityResult:
        """Check quality of a single item."""
        pass
    
    def batch_check(self, items: List[Any]) -> List[QualityResult]:
        """Check quality of multiple items."""
        return [self.check_quality(item) for item in items]


class BaseReporter(ABC):
    """Abstract base class for report generators."""
    
    @abstractmethod
    def generate_report(self, data: Any) -> Dict[str, Any]:
        """Generate a report from data."""
        pass
    
    @abstractmethod
    def save_report(self, report: Dict[str, Any], output_path: Path) -> None:
        """Save report to file."""
        pass


class ProgressTracker:
    """Tracks progress of long-running operations."""
    
    def __init__(self, total_items: int, description: str = "Processing"):
        self.total_items = total_items
        self.description = description
        self.processed_items = 0
        self.failed_items = 0
        self.start_time = datetime.now()
        self.last_update = self.start_time
    
    def update(self, increment: int = 1, failed: bool = False) -> None:
        """Update progress."""
        if failed:
            self.failed_items += increment
        else:
            self.processed_items += increment
        self.last_update = datetime.now()
    
    def get_progress(self) -> Dict[str, Any]:
        """Get current progress information."""
        elapsed = (self.last_update - self.start_time).total_seconds()
        rate = (self.processed_items + self.failed_items) / elapsed if elapsed > 0 else 0
        
        remaining_items = self.total_items - (self.processed_items + self.failed_items)
        eta_seconds = remaining_items / rate if rate > 0 else 0
        
        return {
            "description": self.description,
            "total_items": self.total_items,
            "processed_items": self.processed_items,
            "failed_items": self.failed_items,
            "progress_percent": ((self.processed_items + self.failed_items) / self.total_items) * 100,
            "success_rate": (self.processed_items / (self.processed_items + self.failed_items)) * 100 if (self.processed_items + self.failed_items) > 0 else 0,
            "processing_rate": rate,
            "elapsed_time": elapsed,
            "eta_seconds": eta_seconds,
            "eta_formatted": self._format_time(eta_seconds)
        }
    
    def _format_time(self, seconds: float) -> str:
        """Format time in human-readable format."""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            return f"{seconds/60:.1f}m"
        else:
            return f"{seconds/3600:.1f}h"
    
    def is_complete(self) -> bool:
        """Check if processing is complete."""
        return (self.processed_items + self.failed_items) >= self.total_items