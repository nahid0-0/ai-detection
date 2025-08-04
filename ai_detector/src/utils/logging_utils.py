"""
Logging utilities for the AI Detection Pipeline.

This module provides structured logging capabilities with JSON formatting
and performance monitoring integration.
"""

import logging
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
import psutil
import os


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        
        # Add extra fields if present
        if hasattr(record, 'extra_fields'):
            log_entry.update(record.extra_fields)
        
        return json.dumps(log_entry, ensure_ascii=False)


class PerformanceMonitor:
    """Monitors system performance and resource usage."""
    
    def __init__(self):
        self.process = psutil.Process()
        self.start_time = datetime.now()
        self.last_memory_check = 0
        self.last_cpu_check = 0
    
    def get_memory_usage_mb(self) -> float:
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / 1024 / 1024
    
    def get_cpu_usage_percent(self) -> float:
        """Get current CPU usage percentage."""
        return self.process.cpu_percent()
    
    def get_system_memory_percent(self) -> float:
        """Get system memory usage percentage."""
        return psutil.virtual_memory().percent
    
    def get_system_cpu_percent(self) -> float:
        """Get system CPU usage percentage."""
        return psutil.cpu_percent()
    
    def get_disk_usage(self, path: str = ".") -> Dict[str, float]:
        """Get disk usage statistics."""
        usage = psutil.disk_usage(path)
        return {
            "total_gb": usage.total / 1024**3,
            "used_gb": usage.used / 1024**3,
            "free_gb": usage.free / 1024**3,
            "percent": (usage.used / usage.total) * 100
        }
    
    def check_resource_limits(self, max_memory_percent: float = 80, 
                            max_cpu_percent: float = 80) -> Dict[str, bool]:
        """Check if resource usage is within limits."""
        memory_ok = self.get_system_memory_percent() < max_memory_percent
        cpu_ok = self.get_system_cpu_percent() < max_cpu_percent
        
        return {
            "memory_ok": memory_ok,
            "cpu_ok": cpu_ok,
            "all_ok": memory_ok and cpu_ok
        }
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics."""
        return {
            "process_memory_mb": self.get_memory_usage_mb(),
            "process_cpu_percent": self.get_cpu_usage_percent(),
            "system_memory_percent": self.get_system_memory_percent(),
            "system_cpu_percent": self.get_system_cpu_percent(),
            "disk_usage": self.get_disk_usage(),
            "uptime_seconds": (datetime.now() - self.start_time).total_seconds()
        }


def setup_logging(config: Dict[str, Any], logger_name: str = None) -> logging.Logger:
    """Setup logging configuration."""
    logger = logging.getLogger(logger_name)
    logger.setLevel(getattr(logging, config.get("level", "INFO")))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    
    # File handler if configured
    if config.get("log_to_file", False):
        log_file = Path(config.get("log_file", "logs/pipeline.log"))
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        
        # Setup log rotation if configured
        if config.get("max_log_size_mb"):
            from logging.handlers import RotatingFileHandler
            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=config["max_log_size_mb"] * 1024 * 1024,
                backupCount=config.get("backup_count", 5)
            )
    
    # Setup formatters
    if config.get("format", "json") == "json":
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if config.get("log_to_file", False):
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def log_with_performance(logger: logging.Logger, level: str, message: str, 
                        monitor: PerformanceMonitor, **extra_fields):
    """Log message with performance metrics."""
    extra_fields.update({
        "performance": monitor.get_performance_stats()
    })
    
    # Create log record with extra fields
    record = logging.LogRecord(
        name=logger.name,
        level=getattr(logging, level.upper()),
        pathname="",
        lineno=0,
        msg=message,
        args=(),
        exc_info=None
    )
    record.extra_fields = extra_fields
    
    logger.handle(record)


class ProgressLogger:
    """Logs progress updates with performance monitoring."""
    
    def __init__(self, logger: logging.Logger, total_items: int, 
                 log_interval: int = 100, description: str = "Processing"):
        self.logger = logger
        self.total_items = total_items
        self.log_interval = log_interval
        self.description = description
        self.processed_items = 0
        self.failed_items = 0
        self.start_time = datetime.now()
        self.monitor = PerformanceMonitor()
    
    def update(self, increment: int = 1, failed: bool = False, **extra_info):
        """Update progress and log if needed."""
        if failed:
            self.failed_items += increment
        else:
            self.processed_items += increment
        
        total_processed = self.processed_items + self.failed_items
        
        if total_processed % self.log_interval == 0 or total_processed == self.total_items:
            self._log_progress(**extra_info)
    
    def _log_progress(self, **extra_info):
        """Log current progress."""
        total_processed = self.processed_items + self.failed_items
        elapsed = (datetime.now() - self.start_time).total_seconds()
        rate = total_processed / elapsed if elapsed > 0 else 0
        
        remaining = self.total_items - total_processed
        eta = remaining / rate if rate > 0 else 0
        
        progress_info = {
            "description": self.description,
            "processed": self.processed_items,
            "failed": self.failed_items,
            "total": self.total_items,
            "progress_percent": (total_processed / self.total_items) * 100,
            "success_rate": (self.processed_items / total_processed) * 100 if total_processed > 0 else 0,
            "rate_per_second": rate,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta,
            "performance": self.monitor.get_performance_stats()
        }
        progress_info.update(extra_info)
        
        log_with_performance(
            self.logger, "INFO", 
            f"{self.description}: {total_processed}/{self.total_items} "
            f"({progress_info['progress_percent']:.1f}%) - "
            f"ETA: {eta/60:.1f}m",
            self.monitor,
            **progress_info
        )