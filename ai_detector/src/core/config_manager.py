"""
Configuration management system for the AI Detection Pipeline.

This module provides centralized configuration management using YAML files
with support for environment-specific overrides and parameter validation.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, field
from .exceptions import ConfigurationError
import logging

logger = logging.getLogger(__name__)


@dataclass
class ProcessingConfig:
    """Configuration for data processing operations."""
    target_size: tuple = (512, 512)
    crop_strategy: str = "center"
    output_format: str = "PNG"
    quality: int = 95
    normalize: bool = False
    batch_size: int = 32
    num_workers: int = 4
    memory_limit_gb: float = 8.0
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    stratify: bool = True


@dataclass
class DeepFeatureConfig:
    """Configuration for deep learning feature extraction."""
    model_name: str = "efficientnet_b4"
    feature_layers: list = field(default_factory=lambda: ["features.5", "features.7", "classifier"])
    batch_size: int = 16
    device: str = "auto"
    normalize_features: bool = True


@dataclass
class ForensicFeatureConfig:
    """Configuration for forensic feature extraction."""
    enabled_features: list = field(default_factory=lambda: ["noise", "texture", "frequency", "edge", "color", "metadata"])
    batch_size: int = 8
    num_workers: int = 2
    validate_features: bool = True
    
    # Noise analysis settings
    wavelet_type: str = "db1"
    wavelet_levels: int = 3
    local_window_size: int = 3
    
    # Texture analysis settings
    lbp_radius: int = 3
    lbp_n_points: int = 24
    glcm_distances: list = field(default_factory=lambda: [1, 2, 3])
    glcm_angles: list = field(default_factory=lambda: [0, 45, 90, 135])
    gabor_frequencies: list = field(default_factory=lambda: [0.1, 0.3, 0.5])
    gabor_angles: list = field(default_factory=lambda: [0, 45, 90, 135])
    
    # Frequency analysis settings
    fft_high_freq_radius_ratio: float = 0.25
    dct_block_size: int = 8
    
    # Edge analysis settings
    sobel_kernel_size: int = 3
    canny_low_threshold: int = 50
    canny_high_threshold: int = 150
    laplacian_kernel_size: int = 3
    
    # Color analysis settings
    histogram_bins: int = 256
    color_spaces: list = field(default_factory=lambda: ["RGB"])


@dataclass
class QualityConfig:
    """Configuration for quality assurance."""
    # Image validation
    min_width: int = 64
    min_height: int = 64
    max_file_size_mb: int = 50
    allowed_formats: list = field(default_factory=lambda: ["JPEG", "PNG", "JPG"])
    check_corruption: bool = True
    contrast_threshold: float = 5.0
    
    # Feature validation
    check_nan: bool = True
    check_infinite: bool = True
    outlier_detection: bool = True
    outlier_threshold: float = 3.0
    
    # Performance monitoring
    log_interval: int = 100
    save_progress_interval: int = 500
    memory_check_interval: int = 50
    max_memory_usage: float = 0.8


@dataclass
class SystemConfig:
    """Configuration for system resources and behavior."""
    max_cpu_percent: int = 80
    max_memory_percent: int = 80
    max_retries: int = 3
    retry_delay: float = 1.0
    continue_on_error: bool = True
    enable_checkpointing: bool = True
    checkpoint_interval: int = 1000
    auto_resume: bool = True


@dataclass
class PathsConfig:
    """Configuration for file paths."""
    raw_data: str = "data/raw"
    processed_data: str = "data/processed"
    datasets: str = "data/datasets"
    features: str = "features"
    deep_features: str = "features/deep_learning"
    forensic_features: str = "features/forensic"
    reports: str = "reports"
    logs: str = "logs"
    checkpoints: str = "checkpoints"
    temp: str = "temp"
    cache: str = "cache"


class ConfigurationManager:
    """Manages configuration loading, validation, and access."""
    
    def __init__(self, config_dir: Union[str, Path] = "ai_detector/config"):
        self.config_dir = Path(config_dir)
        self._config = {}
        self._processing_config = None
        self._deep_feature_config = None
        self._forensic_feature_config = None
        self._quality_config = None
        self._system_config = None
        self._paths_config = None
    
    def load_config(self, environment: str = "default") -> Dict[str, Any]:
        """Load configuration from YAML files."""
        try:
            # Load default configuration
            default_config_path = self.config_dir / "default.yaml"
            if not default_config_path.exists():
                raise ConfigurationError(f"Default configuration file not found: {default_config_path}")
            
            with open(default_config_path, 'r') as f:
                self._config = yaml.safe_load(f)
            
            # Load environment-specific overrides
            if environment != "default":
                env_config_path = self.config_dir / f"{environment}.yaml"
                if env_config_path.exists():
                    with open(env_config_path, 'r') as f:
                        env_config = yaml.safe_load(f)
                    self._config = self._merge_configs(self._config, env_config)
                else:
                    logger.warning(f"Environment config file not found: {env_config_path}")
            
            # Validate configuration
            self._validate_config()
            
            # Create configuration objects
            self._create_config_objects()
            
            logger.info(f"Configuration loaded successfully for environment: {environment}")
            return self._config
            
        except Exception as e:
            raise ConfigurationError(f"Failed to load configuration: {str(e)}")
    
    def _merge_configs(self, base_config: Dict, override_config: Dict) -> Dict:
        """Recursively merge configuration dictionaries."""
        merged = base_config.copy()
        
        for key, value in override_config.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = self._merge_configs(merged[key], value)
            else:
                merged[key] = value
        
        return merged
    
    def _validate_config(self) -> None:
        """Validate configuration parameters."""
        required_sections = [
            "data_processing", "feature_extraction", "quality_assurance",
            "logging", "paths", "system"
        ]
        
        for section in required_sections:
            if section not in self._config:
                raise ConfigurationError(f"Required configuration section missing: {section}")
        
        # Validate data processing ratios
        data_proc = self._config["data_processing"]
        ratio_sum = data_proc.get("train_ratio", 0) + data_proc.get("val_ratio", 0) + data_proc.get("test_ratio", 0)
        if abs(ratio_sum - 1.0) > 0.001:
            raise ConfigurationError(f"Dataset split ratios must sum to 1.0, got {ratio_sum}")
        
        # Validate target size
        target_size = data_proc.get("target_size", [512, 512])
        if not isinstance(target_size, list) or len(target_size) != 2:
            raise ConfigurationError("target_size must be a list of two integers [width, height]")
        
        # Validate batch sizes
        if data_proc.get("batch_size", 1) < 1:
            raise ConfigurationError("batch_size must be at least 1")
        
        # Validate memory limits
        if data_proc.get("memory_limit_gb", 1) < 0.5:
            raise ConfigurationError("memory_limit_gb must be at least 0.5")
    
    def _create_config_objects(self) -> None:
        """Create typed configuration objects from loaded config."""
        # Processing configuration
        proc_config = self._config["data_processing"]
        self._processing_config = ProcessingConfig(
            target_size=tuple(proc_config["target_size"]),
            crop_strategy=proc_config["crop_strategy"],
            output_format=proc_config["output_format"],
            quality=proc_config["quality"],
            normalize=proc_config["normalize"],
            batch_size=proc_config["batch_size"],
            num_workers=proc_config["num_workers"],
            memory_limit_gb=proc_config["memory_limit_gb"],
            train_ratio=proc_config["train_ratio"],
            val_ratio=proc_config["val_ratio"],
            test_ratio=proc_config["test_ratio"],
            random_seed=proc_config["random_seed"],
            stratify=proc_config["stratify"]
        )
        
        # Deep feature configuration
        deep_config = self._config["feature_extraction"]["deep_features"]
        self._deep_feature_config = DeepFeatureConfig(
            model_name=deep_config["model_name"],
            feature_layers=deep_config["feature_layers"],
            batch_size=deep_config["batch_size"],
            device=deep_config["device"],
            normalize_features=deep_config["normalize_features"]
        )
        
        # Forensic feature configuration
        forensic_config = self._config["feature_extraction"]["forensic_features"]
        self._forensic_feature_config = ForensicFeatureConfig(
            enabled_features=forensic_config["enabled_features"],
            batch_size=forensic_config["batch_size"],
            num_workers=forensic_config["num_workers"],
            validate_features=forensic_config["validate_features"],
            wavelet_type=forensic_config["noise"]["wavelet_type"],
            wavelet_levels=forensic_config["noise"]["wavelet_levels"],
            local_window_size=forensic_config["noise"]["local_window_size"],
            lbp_radius=forensic_config["texture"]["lbp_radius"],
            lbp_n_points=forensic_config["texture"]["lbp_n_points"],
            glcm_distances=forensic_config["texture"]["glcm_distances"],
            glcm_angles=forensic_config["texture"]["glcm_angles"],
            gabor_frequencies=forensic_config["texture"]["gabor_frequencies"],
            gabor_angles=forensic_config["texture"]["gabor_angles"],
            fft_high_freq_radius_ratio=forensic_config["frequency"]["fft_high_freq_radius_ratio"],
            dct_block_size=forensic_config["frequency"]["dct_block_size"],
            sobel_kernel_size=forensic_config["edge"]["sobel_kernel_size"],
            canny_low_threshold=forensic_config["edge"]["canny_low_threshold"],
            canny_high_threshold=forensic_config["edge"]["canny_high_threshold"],
            laplacian_kernel_size=forensic_config["edge"]["laplacian_kernel_size"],
            histogram_bins=forensic_config["color"]["histogram_bins"],
            color_spaces=forensic_config["color"]["color_spaces"]
        )
        
        # Quality configuration
        qa_config = self._config["quality_assurance"]
        self._quality_config = QualityConfig(
            min_width=qa_config["image_validation"]["min_width"],
            min_height=qa_config["image_validation"]["min_height"],
            max_file_size_mb=qa_config["image_validation"]["max_file_size_mb"],
            allowed_formats=qa_config["image_validation"]["allowed_formats"],
            check_corruption=qa_config["image_validation"]["check_corruption"],
            contrast_threshold=qa_config["image_validation"]["contrast_threshold"],
            check_nan=qa_config["feature_validation"]["check_nan"],
            check_infinite=qa_config["feature_validation"]["check_infinite"],
            outlier_detection=qa_config["feature_validation"]["outlier_detection"],
            outlier_threshold=qa_config["feature_validation"]["outlier_threshold"],
            log_interval=qa_config["performance"]["log_interval"],
            save_progress_interval=qa_config["performance"]["save_progress_interval"],
            memory_check_interval=qa_config["performance"]["memory_check_interval"],
            max_memory_usage=qa_config["performance"]["max_memory_usage"]
        )
        
        # System configuration
        sys_config = self._config["system"]
        self._system_config = SystemConfig(
            max_cpu_percent=sys_config["max_cpu_percent"],
            max_memory_percent=sys_config["max_memory_percent"],
            max_retries=sys_config["max_retries"],
            retry_delay=sys_config["retry_delay"],
            continue_on_error=sys_config["continue_on_error"],
            enable_checkpointing=sys_config["enable_checkpointing"],
            checkpoint_interval=sys_config["checkpoint_interval"],
            auto_resume=sys_config["auto_resume"]
        )
        
        # Paths configuration
        paths_config = self._config["paths"]
        self._paths_config = PathsConfig(
            raw_data=paths_config["raw_data"],
            processed_data=paths_config["processed_data"],
            datasets=paths_config["datasets"],
            features=paths_config["features"],
            deep_features=paths_config["deep_features"],
            forensic_features=paths_config["forensic_features"],
            reports=paths_config["reports"],
            logs=paths_config["logs"],
            checkpoints=paths_config["checkpoints"],
            temp=paths_config["temp"],
            cache=paths_config["cache"]
        )
    
    def get_processing_config(self) -> ProcessingConfig:
        """Get processing configuration."""
        if self._processing_config is None:
            raise ConfigurationError("Configuration not loaded. Call load_config() first.")
        return self._processing_config
    
    def get_deep_feature_config(self) -> DeepFeatureConfig:
        """Get deep feature extraction configuration."""
        if self._deep_feature_config is None:
            raise ConfigurationError("Configuration not loaded. Call load_config() first.")
        return self._deep_feature_config
    
    def get_forensic_feature_config(self) -> ForensicFeatureConfig:
        """Get forensic feature extraction configuration."""
        if self._forensic_feature_config is None:
            raise ConfigurationError("Configuration not loaded. Call load_config() first.")
        return self._forensic_feature_config
    
    def get_quality_config(self) -> QualityConfig:
        """Get quality assurance configuration."""
        if self._quality_config is None:
            raise ConfigurationError("Configuration not loaded. Call load_config() first.")
        return self._quality_config
    
    def get_system_config(self) -> SystemConfig:
        """Get system configuration."""
        if self._system_config is None:
            raise ConfigurationError("Configuration not loaded. Call load_config() first.")
        return self._system_config
    
    def get_paths_config(self) -> PathsConfig:
        """Get paths configuration."""
        if self._paths_config is None:
            raise ConfigurationError("Configuration not loaded. Call load_config() first.")
        return self._paths_config
    
    def get_raw_config(self) -> Dict[str, Any]:
        """Get raw configuration dictionary."""
        return self._config.copy()
    
    def save_config_snapshot(self, output_path: Union[str, Path]) -> None:
        """Save current configuration to file for reproducibility."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            yaml.dump(self._config, f, default_flow_style=False, indent=2)
        
        logger.info(f"Configuration snapshot saved to: {output_path}")


# Global configuration manager instance
config_manager = ConfigurationManager()