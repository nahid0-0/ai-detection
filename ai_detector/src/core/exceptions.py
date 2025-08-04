"""
Custom exceptions for the AI Detection Pipeline.

This module defines custom exception classes used throughout the pipeline
to provide specific error handling and better error messages.
"""


class PipelineError(Exception):
    """Base exception class for all pipeline errors."""
    pass


class ConfigurationError(PipelineError):
    """Raised when configuration is invalid or missing."""
    pass


class ValidationError(PipelineError):
    """Raised when data validation fails."""
    pass


class ProcessingError(PipelineError):
    """Raised when data processing fails."""
    pass


class FeatureExtractionError(PipelineError):
    """Raised when feature extraction fails."""
    pass


class QualityAssuranceError(PipelineError):
    """Raised when quality assurance checks fail."""
    pass


class ResourceError(PipelineError):
    """Raised when system resources are insufficient."""
    pass


class CheckpointError(PipelineError):
    """Raised when checkpoint operations fail."""
    pass