"""
Error handling framework for the AI Detection Pipeline.

This module provides comprehensive error handling capabilities including
context preservation, error recovery, and resumption mechanisms.
"""

import logging
import traceback
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, List, Callable
from datetime import datetime
from dataclasses import dataclass, asdict
import json

from .exceptions import (
    PipelineError, ConfigurationError, ValidationError, 
    ProcessingError, FeatureExtractionError, QualityAssuranceError,
    ResourceError, CheckpointError
)


@dataclass
class ErrorContext:
    """Context information for error handling."""
    error_type: str
    error_message: str
    timestamp: datetime
    module: str
    function: str
    line_number: int
    stack_trace: str
    additional_info: Dict[str, Any]
    recovery_suggestions: List[str]


@dataclass
class ProcessingCheckpoint:
    """Checkpoint data for resuming processing."""
    task_name: str
    total_items: int
    processed_items: int
    failed_items: int
    successful_items: List[str]
    failed_items_list: List[Dict[str, Any]]
    checkpoint_time: datetime
    processing_config: Dict[str, Any]
    additional_state: Dict[str, Any]


class ErrorHandler:
    """Comprehensive error handling with context preservation and recovery."""
    
    def __init__(self, logger: logging.Logger, checkpoint_dir: str = "checkpoints"):
        self.logger = logger
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.error_history: List[ErrorContext] = []
        self.recovery_strategies: Dict[type, Callable] = {}
        
        # Register default recovery strategies
        self._register_default_strategies()
    
    def _register_default_strategies(self):
        """Register default error recovery strategies."""
        self.recovery_strategies[ValidationError] = self._handle_validation_error
        self.recovery_strategies[ProcessingError] = self._handle_processing_error
        self.recovery_strategies[FeatureExtractionError] = self._handle_feature_error
        self.recovery_strategies[ResourceError] = self._handle_resource_error
        self.recovery_strategies[ConfigurationError] = self._handle_config_error
    
    def handle_error(self, error: Exception, context: Dict[str, Any] = None, 
                    critical: bool = False) -> ErrorContext:
        """Handle an error with context preservation."""
        # Extract error information
        error_context = self._create_error_context(error, context or {})
        
        # Log the error
        self._log_error(error_context, critical)
        
        # Store in error history
        self.error_history.append(error_context)
        
        # Try recovery if not critical
        if not critical and type(error) in self.recovery_strategies:
            try:
                self.recovery_strategies[type(error)](error, error_context)
            except Exception as recovery_error:
                self.logger.error(f"Recovery strategy failed: {recovery_error}")
        
        return error_context
    
    def _create_error_context(self, error: Exception, context: Dict[str, Any]) -> ErrorContext:
        """Create error context from exception and additional context."""
        tb = traceback.extract_tb(error.__traceback__)
        last_frame = tb[-1] if tb else None
        
        # Generate recovery suggestions based on error type
        suggestions = self._generate_recovery_suggestions(error, context)
        
        return ErrorContext(
            error_type=type(error).__name__,
            error_message=str(error),
            timestamp=datetime.now(),
            module=last_frame.filename if last_frame else "unknown",
            function=last_frame.name if last_frame else "unknown",
            line_number=last_frame.lineno if last_frame else 0,
            stack_trace=traceback.format_exc(),
            additional_info=context,
            recovery_suggestions=suggestions
        )
    
    def _log_error(self, error_context: ErrorContext, critical: bool):
        """Log error with full context."""
        log_level = logging.CRITICAL if critical else logging.ERROR
        
        error_data = {
            "error_context": asdict(error_context),
            "critical": critical
        }
        
        # Create log record with extra fields
        record = logging.LogRecord(
            name=self.logger.name,
            level=log_level,
            pathname=error_context.module,
            lineno=error_context.line_number,
            msg=f"Error in {error_context.function}: {error_context.error_message}",
            args=(),
            exc_info=None
        )
        record.extra_fields = error_data
        
        self.logger.handle(record)
    
    def _generate_recovery_suggestions(self, error: Exception, 
                                     context: Dict[str, Any]) -> List[str]:
        """Generate recovery suggestions based on error type and context."""
        suggestions = []
        
        if isinstance(error, ValidationError):
            suggestions.extend([
                "Check input data format and integrity",
                "Verify file permissions and accessibility",
                "Ensure input meets validation criteria"
            ])
        elif isinstance(error, ProcessingError):
            suggestions.extend([
                "Check available disk space",
                "Verify input file is not corrupted",
                "Try reducing batch size if memory related"
            ])
        elif isinstance(error, FeatureExtractionError):
            suggestions.extend([
                "Check if image dimensions are valid",
                "Verify model files are accessible",
                "Try reducing batch size for memory issues"
            ])
        elif isinstance(error, ResourceError):
            suggestions.extend([
                "Free up system memory",
                "Reduce batch size or number of workers",
                "Check available disk space"
            ])
        elif isinstance(error, ConfigurationError):
            suggestions.extend([
                "Check configuration file syntax",
                "Verify all required parameters are present",
                "Validate parameter values are within acceptable ranges"
            ])
        
        # Add context-specific suggestions
        if "image_path" in context:
            suggestions.append(f"Check image file: {context['image_path']}")
        if "batch_size" in context:
            suggestions.append(f"Try reducing batch size from {context['batch_size']}")
        
        return suggestions
    
    def save_checkpoint(self, checkpoint: ProcessingCheckpoint) -> Path:
        """Save processing checkpoint for resumption."""
        try:
            checkpoint_file = self.checkpoint_dir / f"{checkpoint.task_name}_{checkpoint.checkpoint_time.strftime('%Y%m%d_%H%M%S')}.pkl"
            
            with open(checkpoint_file, 'wb') as f:
                pickle.dump(checkpoint, f)
            
            # Also save as JSON for human readability
            json_file = checkpoint_file.with_suffix('.json')
            checkpoint_dict = asdict(checkpoint)
            checkpoint_dict['checkpoint_time'] = checkpoint.checkpoint_time.isoformat()
            
            with open(json_file, 'w') as f:
                json.dump(checkpoint_dict, f, indent=2, default=str)
            
            self.logger.info(f"Checkpoint saved: {checkpoint_file}")
            return checkpoint_file
            
        except Exception as e:
            raise CheckpointError(f"Failed to save checkpoint: {e}")
    
    def load_checkpoint(self, checkpoint_file: Path) -> ProcessingCheckpoint:
        """Load processing checkpoint for resumption."""
        try:
            with open(checkpoint_file, 'rb') as f:
                checkpoint = pickle.load(f)
            
            self.logger.info(f"Checkpoint loaded: {checkpoint_file}")
            return checkpoint
            
        except Exception as e:
            raise CheckpointError(f"Failed to load checkpoint: {e}")
    
    def list_checkpoints(self, task_name: str = None) -> List[Path]:
        """List available checkpoints."""
        pattern = f"{task_name}_*.pkl" if task_name else "*.pkl"
        return sorted(self.checkpoint_dir.glob(pattern))
    
    def cleanup_old_checkpoints(self, keep_count: int = 5):
        """Clean up old checkpoint files."""
        checkpoints = self.list_checkpoints()
        if len(checkpoints) > keep_count:
            for checkpoint in checkpoints[:-keep_count]:
                try:
                    checkpoint.unlink()
                    # Also remove JSON file
                    json_file = checkpoint.with_suffix('.json')
                    if json_file.exists():
                        json_file.unlink()
                    self.logger.info(f"Removed old checkpoint: {checkpoint}")
                except Exception as e:
                    self.logger.warning(f"Failed to remove checkpoint {checkpoint}: {e}")
    
    def get_error_summary(self) -> Dict[str, Any]:
        """Get summary of all errors encountered."""
        if not self.error_history:
            return {"total_errors": 0, "error_types": {}, "recent_errors": []}
        
        error_types = {}
        for error in self.error_history:
            error_types[error.error_type] = error_types.get(error.error_type, 0) + 1
        
        recent_errors = [
            {
                "type": error.error_type,
                "message": error.error_message,
                "timestamp": error.timestamp.isoformat(),
                "suggestions": error.recovery_suggestions
            }
            for error in self.error_history[-10:]  # Last 10 errors
        ]
        
        return {
            "total_errors": len(self.error_history),
            "error_types": error_types,
            "recent_errors": recent_errors
        }
    
    # Recovery strategy implementations
    def _handle_validation_error(self, error: ValidationError, context: ErrorContext):
        """Handle validation errors."""
        self.logger.info("Attempting validation error recovery...")
        # Implementation depends on specific validation error
        pass
    
    def _handle_processing_error(self, error: ProcessingError, context: ErrorContext):
        """Handle processing errors."""
        self.logger.info("Attempting processing error recovery...")
        # Could implement retry logic, alternative processing methods, etc.
        pass
    
    def _handle_feature_error(self, error: FeatureExtractionError, context: ErrorContext):
        """Handle feature extraction errors."""
        self.logger.info("Attempting feature extraction error recovery...")
        # Could implement fallback feature extraction methods
        pass
    
    def _handle_resource_error(self, error: ResourceError, context: ErrorContext):
        """Handle resource errors."""
        self.logger.info("Attempting resource error recovery...")
        # Could implement resource cleanup, batch size reduction, etc.
        pass
    
    def _handle_config_error(self, error: ConfigurationError, context: ErrorContext):
        """Handle configuration errors."""
        self.logger.info("Attempting configuration error recovery...")
        # Could implement default configuration loading
        pass


def with_error_handling(error_handler: ErrorHandler, critical: bool = False):
    """Decorator for automatic error handling."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                context = {
                    "function": func.__name__,
                    "args": str(args)[:200],  # Truncate long args
                    "kwargs": str(kwargs)[:200]
                }
                error_handler.handle_error(e, context, critical)
                if critical:
                    raise
                return None
        return wrapper
    return decorator


class ProgressCheckpointer:
    """Manages progress checkpointing during long-running operations."""
    
    def __init__(self, error_handler: ErrorHandler, task_name: str, 
                 total_items: int, checkpoint_interval: int = 100):
        self.error_handler = error_handler
        self.task_name = task_name
        self.total_items = total_items
        self.checkpoint_interval = checkpoint_interval
        self.processed_items = 0
        self.failed_items = 0
        self.successful_items = []
        self.failed_items_list = []
        self.processing_config = {}
        self.additional_state = {}
        self.start_time = datetime.now()
    
    def update_progress(self, item_id: str, success: bool, error_info: Dict = None):
        """Update progress and checkpoint if needed."""
        if success:
            self.processed_items += 1
            self.successful_items.append(item_id)
        else:
            self.failed_items += 1
            self.failed_items_list.append({
                "item_id": item_id,
                "error_info": error_info or {},
                "timestamp": datetime.now().isoformat()
            })
        
        total_processed = self.processed_items + self.failed_items
        if total_processed % self.checkpoint_interval == 0:
            self.save_checkpoint()
    
    def save_checkpoint(self):
        """Save current progress checkpoint."""
        checkpoint = ProcessingCheckpoint(
            task_name=self.task_name,
            total_items=self.total_items,
            processed_items=self.processed_items,
            failed_items=self.failed_items,
            successful_items=self.successful_items.copy(),
            failed_items_list=self.failed_items_list.copy(),
            checkpoint_time=datetime.now(),
            processing_config=self.processing_config.copy(),
            additional_state=self.additional_state.copy()
        )
        
        self.error_handler.save_checkpoint(checkpoint)
    
    def load_from_checkpoint(self, checkpoint_file: Path):
        """Load progress from checkpoint file."""
        checkpoint = self.error_handler.load_checkpoint(checkpoint_file)
        
        self.processed_items = checkpoint.processed_items
        self.failed_items = checkpoint.failed_items
        self.successful_items = checkpoint.successful_items
        self.failed_items_list = checkpoint.failed_items_list
        self.processing_config = checkpoint.processing_config
        self.additional_state = checkpoint.additional_state
        
        return checkpoint