"""
Report generation module for AI detection pipeline.

This module provides comprehensive report generation capabilities including
processing statistics, performance analysis, data quality reports, and
executive summaries with visualizations and actionable insights.
"""

import logging
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Any
from dataclasses import dataclass, field
from datetime import datetime
import json
import warnings

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.backends.backend_pdf import PdfPages
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    import plotly.offline as pyo
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    print("Warning: Visualization libraries not available. Some report features will be limited.")

from ..core.base_classes import ProcessingResult, FeatureResult
from ..utils.logging_utils import get_logger

# Import result types from other modules
try:
    from ..data_processing.validator import ValidationResult, ValidationStats
    from ..data_processing.preprocessor import PreprocessingResult, PreprocessingStats
    from ..data_processing.splitter import SplitResult
    from ..feature_extraction.deep_extractor import DeepFeatureStats
    from ..feature_extraction.forensic_extractor import ForensicFeatureStats
    from ..feature_extraction.feature_validator import ValidationResult as FeatureValidationResult, ValidationStats as FeatureValidationStats
    from .data_quality_checker import QualityResult, QualityStats
except ImportError:
    # Handle cases where modules might not be available
    pass

logger = get_logger(__name__)


@dataclass
class ReportConfig:
    """Configuration for report generation."""
    # Report types to generate
    include_executive_summary: bool = True
    include_processing_details: bool = True
    include_performance_analysis: bool = True
    include_quality_assessment: bool = True
    include_visualizations: bool = True
    include_recommendations: bool = True
    
    # Output formats
    generate_html: bool = True
    generate_pdf: bool = True
    generate_json: bool = True
    generate_csv: bool = True
    
    # Visualization settings
    plot_style: str = 'seaborn-v0_8'  # matplotlib style
    color_palette: str = 'viridis'
    figure_size: Tuple[int, int] = (12, 8)
    dpi: int = 300
    
    # Report customization
    company_name: str = "AI Detection Pipeline"
    project_name: str = "Image Analysis Project"
    report_title: str = "Pipeline Processing Report"
    include_timestamps: bool = True
    include_system_info: bool = True
    
    # Data filtering
    max_detail_items: int = 100  # Maximum items to show in detailed sections
    min_quality_threshold: float = 0.5  # Minimum quality score to highlight
    
    def __post_init__(self):
        """Validate configuration parameters."""
        if not any([self.generate_html, self.generate_pdf, self.generate_json, self.generate_csv]):
            raise ValueError("At least one output format must be enabled")


@dataclass
class PipelineReport:
    """Comprehensive pipeline processing report."""
    # Report metadata
    report_id: str = ""
    generation_time: datetime = field(default_factory=datetime.now)
    config: Optional[ReportConfig] = None
    
    # Executive summary
    executive_summary: Dict[str, Any] = field(default_factory=dict)
    
    # Component reports
    validation_report: Optional[Dict] = None
    preprocessing_report: Optional[Dict] = None
    splitting_report: Optional[Dict] = None
    deep_feature_report: Optional[Dict] = None
    forensic_feature_report: Optional[Dict] = None
    feature_validation_report: Optional[Dict] = None
    quality_report: Optional[Dict] = None
    
    # Performance analysis
    performance_analysis: Dict[str, Any] = field(default_factory=dict)
    
    # Recommendations
    recommendations: List[str] = field(default_factory=list)
    
    # File paths for generated reports
    output_files: Dict[str, Path] = field(default_factory=dict)


class ReportGenerator:
    """
    Comprehensive report generator for AI detection pipeline.
    
    Features:
    - Executive summaries with key metrics and insights
    - Detailed processing reports from all pipeline components
    - Performance analysis with resource usage and timing
    - Data quality assessment with visualizations
    - Cross-component correlation analysis
    - Actionable recommendations for improvements
    - Multiple output formats (HTML, PDF, JSON, CSV)
    - Interactive visualizations and dashboards
    - Customizable report templates and branding
    """
    
    def __init__(self, config: Optional[ReportConfig] = None):
        """
        Initialize ReportGenerator with configuration.
        
        Args:
            config: ReportConfig object with generation parameters
        """
        self.config = config or ReportConfig()
        
        if not VISUALIZATION_AVAILABLE and self.config.include_visualizations:
            logger.warning("Visualization libraries not available. Disabling visualizations.")
            self.config.include_visualizations = False
        
        # Set up plotting style
        if VISUALIZATION_AVAILABLE and self.config.include_visualizations:
            try:
                plt.style.use(self.config.plot_style)
                sns.set_palette(self.config.color_palette)
            except Exception as e:
                logger.warning(f"Could not set plot style: {e}")
        
        logger.info(f"ReportGenerator initialized with formats: "
                   f"HTML={self.config.generate_html}, PDF={self.config.generate_pdf}, "
                   f"JSON={self.config.generate_json}, CSV={self.config.generate_csv}")
    
    def generate_comprehensive_report(self,
                                    validation_results: Optional[Tuple[List, Any]] = None,
                                    preprocessing_results: Optional[Tuple[List, Any]] = None,
                                    splitting_results: Optional[Any] = None,
                                    deep_feature_results: Optional[Tuple[List, Any]] = None,
                                    forensic_feature_results: Optional[Tuple[List, Any]] = None,
                                    feature_validation_results: Optional[Tuple[List, Any]] = None,
                                    quality_results: Optional[Tuple[List, Any]] = None,
                                    output_dir: Union[str, Path] = "reports") -> PipelineReport:
        """
        Generate comprehensive report from all pipeline components.
        
        Args:
            validation_results: Tuple of (results, stats) from image validation
            preprocessing_results: Tuple of (results, stats) from preprocessing
            splitting_results: Results from dataset splitting
            deep_feature_results: Tuple of (results, stats) from deep feature extraction
            forensic_feature_results: Tuple of (results, stats) from forensic feature extraction
            feature_validation_results: Tuple of (results, stats) from feature validation
            quality_results: Tuple of (results, stats) from quality assessment
            output_dir: Directory to save generated reports
            
        Returns:
            PipelineReport with all generated content and file paths
        """
        start_time = time.time()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate unique report ID
        report_id = f"pipeline_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"Generating comprehensive pipeline report: {report_id}")
        
        # Initialize report
        report = PipelineReport(
            report_id=report_id,
            config=self.config
        )
        
        try:
            # Process individual component reports
            if validation_results:
                report.validation_report = self._process_validation_results(*validation_results)
            
            if preprocessing_results:
                report.preprocessing_report = self._process_preprocessing_results(*preprocessing_results)
            
            if splitting_results:
                report.splitting_report = self._process_splitting_results(splitting_results)
            
            if deep_feature_results:
                report.deep_feature_report = self._process_deep_feature_results(*deep_feature_results)
            
            if forensic_feature_results:
                report.forensic_feature_report = self._process_forensic_feature_results(*forensic_feature_results)
            
            if feature_validation_results:
                report.feature_validation_report = self._process_feature_validation_results(*feature_validation_results)
            
            if quality_results:
                report.quality_report = self._process_quality_results(*quality_results)
            
            # Generate executive summary
            if self.config.include_executive_summary:
                report.executive_summary = self._generate_executive_summary(report)
            
            # Generate performance analysis
            if self.config.include_performance_analysis:
                report.performance_analysis = self._generate_performance_analysis(report)
            
            # Generate recommendations
            if self.config.include_recommendations:
                report.recommendations = self._generate_recommendations(report)
            
            # Generate output files
            report.output_files = self._generate_output_files(report, output_dir)
            
            processing_time = time.time() - start_time
            logger.info(f"Report generation completed in {processing_time:.2f}s")
            
            # Add generation metadata
            report.executive_summary['generation_metadata'] = {
                'processing_time': f"{processing_time:.2f}s",
                'output_files': len(report.output_files),
                'total_components': sum(1 for r in [
                    report.validation_report, report.preprocessing_report, report.splitting_report,
                    report.deep_feature_report, report.forensic_feature_report,
                    report.feature_validation_report, report.quality_report
                ] if r is not None)
            }
            
        except Exception as e:
            logger.error(f"Error generating comprehensive report: {e}", exc_info=True)
            report.executive_summary['error'] = str(e)
        
        return report
    
    def _process_validation_results(self, results: List, stats: Any) -> Dict[str, Any]:
        """Process image validation results into report format."""
        try:
            return {
                'component': 'Image Validation',
                'summary': {
                    'total_images': getattr(stats, 'total_images', len(results)),
                    'valid_images': getattr(stats, 'valid_images', sum(1 for r in results if getattr(r, 'is_valid', False))),
                    'success_rate': f"{getattr(stats, 'success_rate', 0):.1f}%",
                    'processing_time': f"{getattr(stats, 'processing_time', 0):.2f}s"
                },
                'detailed_metrics': {
                    'corrupted_images': getattr(stats, 'corrupted_images', 0),
                    'unsupported_formats': getattr(stats, 'unsupported_formats', 0),
                    'oversized_images': getattr(stats, 'oversized_images', 0),
                    'undersized_images': getattr(stats, 'undersized_images', 0),
                    'format_distribution': getattr(stats, 'format_distribution', {}),
                    'error_distribution': getattr(stats, 'error_distribution', {})
                },
                'quality_indicators': {
                    'average_file_size_mb': getattr(stats, 'average_file_size_mb', 0),
                    'total_size_mb': getattr(stats, 'total_size_mb', 0)
                }
            }
        except Exception as e:
            logger.warning(f"Error processing validation results: {e}")
            return {'component': 'Image Validation', 'error': str(e)}
    
    def _process_preprocessing_results(self, results: List, stats: Any) -> Dict[str, Any]:
        """Process preprocessing results into report format."""
        try:
            return {
                'component': 'Image Preprocessing',
                'summary': {
                    'total_images': getattr(stats, 'total_images', len(results)),
                    'successful_images': getattr(stats, 'successful_images', sum(1 for r in results if getattr(r, 'success', False))),
                    'success_rate': f"{getattr(stats, 'success_rate', 0):.1f}%",
                    'processing_time': f"{getattr(stats, 'total_processing_time', 0):.2f}s"
                },
                'detailed_metrics': {
                    'failed_images': getattr(stats, 'failed_images', 0),
                    'skipped_images': getattr(stats, 'skipped_images', 0),
                    'average_size_reduction': f"{getattr(stats, 'average_size_reduction', 0):.1f}%",
                    'total_size_reduction': f"{getattr(stats, 'total_size_reduction', 0):.1f}%"
                },
                'file_statistics': {
                    'total_original_size_mb': getattr(stats, 'total_original_size_mb', 0),
                    'total_processed_size_mb': getattr(stats, 'total_processed_size_mb', 0)
                }
            }
        except Exception as e:
            logger.warning(f"Error processing preprocessing results: {e}")
            return {'component': 'Image Preprocessing', 'error': str(e)}
    
    def _process_splitting_results(self, results: Any) -> Dict[str, Any]:
        """Process dataset splitting results into report format."""
        try:
            return {
                'component': 'Dataset Splitting',
                'summary': {
                    'splits_created': getattr(results, 'splits_created', {}),
                    'balance_score': f"{getattr(results, 'balance_score', 0):.3f}",
                    'leakage_detected': getattr(results, 'leakage_detected', False),
                    'processing_time': f"{getattr(results, 'processing_time', 0):.2f}s"
                },
                'class_distribution': getattr(results, 'class_distribution', {}),
                'split_paths': {k: str(v) for k, v in getattr(results, 'split_paths', {}).items()}
            }
        except Exception as e:
            logger.warning(f"Error processing splitting results: {e}")
            return {'component': 'Dataset Splitting', 'error': str(e)}
    
    def _process_deep_feature_results(self, results: List, stats: Any) -> Dict[str, Any]:
        """Process deep feature extraction results into report format."""
        try:
            return {
                'component': 'Deep Feature Extraction',
                'summary': {
                    'total_images': getattr(stats, 'total_images', len(results)),
                    'successful_extractions': getattr(stats, 'successful_extractions', 0),
                    'success_rate': f"{getattr(stats, 'success_rate', 0):.1f}%",
                    'processing_time': f"{getattr(stats, 'total_processing_time', 0):.2f}s"
                },
                'detailed_metrics': {
                    'feature_dimensions': getattr(stats, 'feature_dimensions', 0),
                    'model_load_time': f"{getattr(stats, 'model_load_time', 0):.2f}s",
                    'average_batch_time': f"{getattr(stats, 'average_batch_time', 0):.4f}s",
                    'gpu_used': getattr(stats, 'gpu_used', False),
                    'memory_peak_mb': getattr(stats, 'memory_peak_mb', 0)
                },
                'error_analysis': getattr(stats, 'error_distribution', {})
            }
        except Exception as e:
            logger.warning(f"Error processing deep feature results: {e}")
            return {'component': 'Deep Feature Extraction', 'error': str(e)}
    
    def _process_forensic_feature_results(self, results: List, stats: Any) -> Dict[str, Any]:
        """Process forensic feature extraction results into report format."""
        try:
            return {
                'component': 'Forensic Feature Extraction',
                'summary': {
                    'total_images': getattr(stats, 'total_images', len(results)),
                    'successful_extractions': getattr(stats, 'successful_extractions', 0),
                    'success_rate': f"{getattr(stats, 'success_rate', 0):.1f}%",
                    'processing_time': f"{getattr(stats, 'total_processing_time', 0):.2f}s"
                },
                'detailed_metrics': {
                    'total_feature_dimensions': getattr(stats, 'total_feature_dimensions', 0),
                    'feature_extraction_times': getattr(stats, 'feature_extraction_times', {}),
                    'feature_dimensions': getattr(stats, 'feature_dimensions', {})
                },
                'error_analysis': getattr(stats, 'error_distribution', {})
            }
        except Exception as e:
            logger.warning(f"Error processing forensic feature results: {e}")
            return {'component': 'Forensic Feature Extraction', 'error': str(e)}
    
    def _process_feature_validation_results(self, results: List, stats: Any) -> Dict[str, Any]:
        """Process feature validation results into report format."""
        try:
            return {
                'component': 'Feature Validation',
                'summary': {
                    'total_feature_sets': getattr(stats, 'total_feature_sets', len(results)),
                    'valid_feature_sets': getattr(stats, 'valid_feature_sets', 0),
                    'success_rate': f"{getattr(stats, 'validation_success_rate', 0):.1f}%",
                    'average_quality_score': f"{getattr(stats, 'average_quality_score', 0):.3f}"
                },
                'detailed_metrics': {
                    'common_issues': getattr(stats, 'common_issues', {}),
                    'processing_time': f"{getattr(stats, 'total_processing_time', 0):.2f}s"
                }
            }
        except Exception as e:
            logger.warning(f"Error processing feature validation results: {e}")
            return {'component': 'Feature Validation', 'error': str(e)}
    
    def _process_quality_results(self, results: List, stats: Any) -> Dict[str, Any]:
        """Process data quality results into report format."""
        try:
            return {
                'component': 'Data Quality Assessment',
                'summary': {
                    'total_datasets': getattr(stats, 'total_datasets', len(results)),
                    'overall_quality_score': f"{getattr(stats, 'overall_quality_score', 0):.3f}",
                    'processing_time': f"{getattr(stats, 'processing_time', 0):.2f}s"
                },
                'quality_distribution': {
                    level.name if hasattr(level, 'name') else str(level): count 
                    for level, count in getattr(stats, 'quality_distribution', {}).items()
                },
                'detailed_metrics': {
                    'average_scores': getattr(stats, 'average_scores', {}),
                    'common_issues': getattr(stats, 'common_issues', {})
                }
            }
        except Exception as e:
            logger.warning(f"Error processing quality results: {e}")
            return {'component': 'Data Quality Assessment', 'error': str(e)}
    
    def _generate_executive_summary(self, report: PipelineReport) -> Dict[str, Any]:
        """Generate executive summary from all component reports."""
        summary = {
            'report_metadata': {
                'report_id': report.report_id,
                'generation_time': report.generation_time.isoformat(),
                'project_name': self.config.project_name,
                'company_name': self.config.company_name
            },
            'pipeline_overview': {},
            'key_metrics': {},
            'success_indicators': {},
            'areas_of_concern': [],
            'overall_assessment': 'Unknown'
        }
        
        try:
            # Collect key metrics from all components
            total_items = 0
            successful_items = 0
            total_processing_time = 0.0
            components_processed = 0
            
            component_summaries = []
            
            for component_name, component_report in [
                ('validation', report.validation_report),
                ('preprocessing', report.preprocessing_report),
                ('splitting', report.splitting_report),
                ('deep_features', report.deep_feature_report),
                ('forensic_features', report.forensic_feature_report),
                ('feature_validation', report.feature_validation_report),
                ('quality', report.quality_report)
            ]:
                if component_report and 'summary' in component_report:
                    components_processed += 1
                    comp_summary = component_report['summary']
                    
                    # Extract common metrics
                    comp_total = 0
                    comp_successful = 0
                    comp_time = 0.0
                    
                    # Try different field names for totals
                    for total_field in ['total_images', 'total_datasets', 'total_feature_sets']:
                        if total_field in comp_summary:
                            comp_total = comp_summary[total_field]
                            break
                    
                    # Try different field names for successful items
                    for success_field in ['valid_images', 'successful_images', 'successful_extractions', 'valid_feature_sets']:
                        if success_field in comp_summary:
                            comp_successful = comp_summary[success_field]
                            break
                    
                    # Extract processing time
                    for time_field in ['processing_time', 'total_processing_time']:
                        if time_field in comp_summary:
                            time_str = comp_summary[time_field]
                            if isinstance(time_str, str) and time_str.endswith('s'):
                                comp_time = float(time_str[:-1])
                            elif isinstance(time_str, (int, float)):
                                comp_time = float(time_str)
                            break
                    
                    total_items += comp_total
                    successful_items += comp_successful
                    total_processing_time += comp_time
                    
                    # Add to component summaries
                    component_summaries.append({
                        'component': component_report.get('component', component_name),
                        'total_items': comp_total,
                        'successful_items': comp_successful,
                        'success_rate': comp_summary.get('success_rate', '0%'),
                        'processing_time': f"{comp_time:.2f}s"
                    })
            
            # Calculate overall metrics
            overall_success_rate = (successful_items / total_items * 100) if total_items > 0 else 0
            
            summary['pipeline_overview'] = {
                'components_processed': components_processed,
                'total_items_processed': total_items,
                'overall_success_rate': f"{overall_success_rate:.1f}%",
                'total_processing_time': f"{total_processing_time:.2f}s",
                'average_time_per_item': f"{total_processing_time/total_items:.4f}s" if total_items > 0 else "0s"
            }
            
            summary['key_metrics'] = {
                'component_summaries': component_summaries
            }
            
            # Determine overall assessment
            if overall_success_rate >= 95:
                summary['overall_assessment'] = 'Excellent'
            elif overall_success_rate >= 85:
                summary['overall_assessment'] = 'Good'
            elif overall_success_rate >= 70:
                summary['overall_assessment'] = 'Fair'
            elif overall_success_rate >= 50:
                summary['overall_assessment'] = 'Poor'
            else:
                summary['overall_assessment'] = 'Critical'
            
            # Identify success indicators and concerns
            success_indicators = []
            areas_of_concern = []
            
            for comp_summary in component_summaries:
                success_rate_str = comp_summary['success_rate']
                if success_rate_str.endswith('%'):
                    success_rate = float(success_rate_str[:-1])
                    
                    if success_rate >= 95:
                        success_indicators.append(f"{comp_summary['component']}: Excellent performance ({success_rate_str})")
                    elif success_rate < 70:
                        areas_of_concern.append(f"{comp_summary['component']}: Low success rate ({success_rate_str})")
            
            summary['success_indicators'] = success_indicators
            summary['areas_of_concern'] = areas_of_concern
            
        except Exception as e:
            logger.warning(f"Error generating executive summary: {e}")
            summary['error'] = str(e)
        
        return summary    

    def _generate_performance_analysis(self, report: PipelineReport) -> Dict[str, Any]:
        """Generate performance analysis from all component reports."""
        analysis = {
            'processing_times': {},
            'throughput_analysis': {},
            'resource_utilization': {},
            'bottleneck_analysis': {},
            'efficiency_metrics': {}
        }
        
        try:
            # Collect processing times from all components
            component_times = {}
            component_throughputs = {}
            
            for component_name, component_report in [
                ('validation', report.validation_report),
                ('preprocessing', report.preprocessing_report),
                ('deep_features', report.deep_feature_report),
                ('forensic_features', report.forensic_feature_report),
                ('feature_validation', report.feature_validation_report),
                ('quality', report.quality_report)
            ]:
                if component_report and 'summary' in component_report:
                    summary = component_report['summary']
                    
                    # Extract processing time
                    processing_time = 0.0
                    for time_field in ['processing_time', 'total_processing_time']:
                        if time_field in summary:
                            time_str = summary[time_field]
                            if isinstance(time_str, str) and time_str.endswith('s'):
                                processing_time = float(time_str[:-1])
                            break
                    
                    component_times[component_name] = processing_time
                    
                    # Calculate throughput (items per second)
                    total_items = 0
                    for total_field in ['total_images', 'total_datasets', 'total_feature_sets']:
                        if total_field in summary:
                            total_items = summary[total_field]
                            break
                    
                    if processing_time > 0 and total_items > 0:
                        throughput = total_items / processing_time
                        component_throughputs[component_name] = throughput
            
            analysis['processing_times'] = component_times
            analysis['throughput_analysis'] = {
                'items_per_second': component_throughputs,
                'total_pipeline_time': sum(component_times.values()),
                'average_throughput': np.mean(list(component_throughputs.values())) if component_throughputs else 0
            }
            
            # Identify bottlenecks
            if component_times:
                slowest_component = max(component_times.items(), key=lambda x: x[1])
                fastest_component = min(component_times.items(), key=lambda x: x[1])
                
                analysis['bottleneck_analysis'] = {
                    'slowest_component': {
                        'name': slowest_component[0],
                        'time': f"{slowest_component[1]:.2f}s",
                        'percentage_of_total': f"{slowest_component[1]/sum(component_times.values())*100:.1f}%"
                    },
                    'fastest_component': {
                        'name': fastest_component[0],
                        'time': f"{fastest_component[1]:.2f}s"
                    }
                }
            
            # Resource utilization (from deep features if available)
            if report.deep_feature_report and 'detailed_metrics' in report.deep_feature_report:
                metrics = report.deep_feature_report['detailed_metrics']
                analysis['resource_utilization'] = {
                    'gpu_used': metrics.get('gpu_used', False),
                    'memory_peak_mb': metrics.get('memory_peak_mb', 0),
                    'model_load_time': metrics.get('model_load_time', '0s')
                }
            
            # Efficiency metrics
            total_time = sum(component_times.values())
            total_throughput = sum(component_throughputs.values())
            
            analysis['efficiency_metrics'] = {
                'overall_efficiency_score': min(100, total_throughput * 10) if total_throughput > 0 else 0,
                'time_distribution': {k: f"{v/total_time*100:.1f}%" for k, v in component_times.items()} if total_time > 0 else {},
                'parallel_processing_potential': len([t for t in component_times.values() if t > 1.0])  # Components taking >1s
            }
            
        except Exception as e:
            logger.warning(f"Error generating performance analysis: {e}")
            analysis['error'] = str(e)
        
        return analysis
    
    def _generate_recommendations(self, report: PipelineReport) -> List[str]:
        """Generate actionable recommendations based on report analysis."""
        recommendations = []
        
        try:
            # Performance-based recommendations
            if report.performance_analysis and 'bottleneck_analysis' in report.performance_analysis:
                bottleneck = report.performance_analysis['bottleneck_analysis']
                if 'slowest_component' in bottleneck:
                    slowest = bottleneck['slowest_component']
                    if float(slowest['percentage_of_total'].rstrip('%')) > 50:
                        recommendations.append(f"Optimize {slowest['name']} component - it accounts for {slowest['percentage_of_total']} of processing time")
            
            # Component-specific recommendations
            component_reports = [
                ('validation', report.validation_report),
                ('preprocessing', report.preprocessing_report),
                ('deep_features', report.deep_feature_report),
                ('forensic_features', report.forensic_feature_report),
                ('feature_validation', report.feature_validation_report),
                ('quality', report.quality_report)
            ]
            
            for component_name, component_report in component_reports:
                if component_report and 'summary' in component_report:
                    summary = component_report['summary']
                    
                    # Check success rates
                    success_rate_str = summary.get('success_rate', '0%')
                    if success_rate_str.endswith('%'):
                        success_rate = float(success_rate_str[:-1])
                        
                        if success_rate < 70:
                            recommendations.append(f"Investigate {component_name} failures - success rate is only {success_rate_str}")
                        elif success_rate < 90:
                            recommendations.append(f"Consider improvements to {component_name} - success rate could be higher than {success_rate_str}")
            
            # Resource utilization recommendations
            if report.performance_analysis and 'resource_utilization' in report.performance_analysis:
                resources = report.performance_analysis['resource_utilization']
                if not resources.get('gpu_used', False):
                    recommendations.append("Consider enabling GPU acceleration for deep feature extraction to improve performance")
                
                memory_peak = resources.get('memory_peak_mb', 0)
                if memory_peak > 8000:  # > 8GB
                    recommendations.append("High memory usage detected - consider reducing batch sizes or implementing memory optimization")
            
            # Quality-based recommendations
            if report.quality_report and 'summary' in report.quality_report:
                quality_score_str = report.quality_report['summary'].get('overall_quality_score', '0.000')
                quality_score = float(quality_score_str)
                
                if quality_score < 0.7:
                    recommendations.append("Data quality is below recommended threshold - implement data cleaning procedures")
                elif quality_score < 0.85:
                    recommendations.append("Consider additional data quality improvements to reach excellent quality standards")
            
            # Executive summary recommendations
            if report.executive_summary and 'overall_assessment' in report.executive_summary:
                assessment = report.executive_summary['overall_assessment']
                
                if assessment in ['Poor', 'Critical']:
                    recommendations.append("Pipeline performance is below acceptable levels - comprehensive review and optimization needed")
                elif assessment == 'Fair':
                    recommendations.append("Pipeline performance is adequate but has room for improvement")
            
            # Default recommendations if none generated
            if not recommendations:
                recommendations.append("Pipeline is performing well - continue monitoring for any degradation")
                recommendations.append("Consider implementing automated quality gates for continuous improvement")
            
        except Exception as e:
            logger.warning(f"Error generating recommendations: {e}")
            recommendations.append(f"Error generating recommendations: {str(e)}")
        
        return recommendations
    
    def _generate_output_files(self, report: PipelineReport, output_dir: Path) -> Dict[str, Path]:
        """Generate output files in requested formats."""
        output_files = {}
        
        try:
            # Generate JSON report
            if self.config.generate_json:
                json_path = output_dir / f"{report.report_id}.json"
                json_data = self._convert_report_to_dict(report)
                
                with open(json_path, 'w') as f:
                    json.dump(json_data, f, indent=2, default=str)
                
                output_files['json'] = json_path
                logger.info(f"JSON report saved to {json_path}")
            
            # Generate HTML report
            if self.config.generate_html:
                html_path = output_dir / f"{report.report_id}.html"
                html_content = self._generate_html_report(report)
                
                with open(html_path, 'w', encoding='utf-8') as f:
                    f.write(html_content)
                
                output_files['html'] = html_path
                logger.info(f"HTML report saved to {html_path}")
            
            # Generate CSV summaries
            if self.config.generate_csv:
                csv_dir = output_dir / f"{report.report_id}_csv"
                csv_dir.mkdir(exist_ok=True)
                
                csv_files = self._generate_csv_reports(report, csv_dir)
                output_files.update(csv_files)
            
            # Generate PDF report
            if self.config.generate_pdf and VISUALIZATION_AVAILABLE:
                pdf_path = output_dir / f"{report.report_id}.pdf"
                self._generate_pdf_report(report, pdf_path)
                output_files['pdf'] = pdf_path
                logger.info(f"PDF report saved to {pdf_path}")
            
        except Exception as e:
            logger.error(f"Error generating output files: {e}")
            output_files['error'] = str(e)
        
        return output_files
    
    def _convert_report_to_dict(self, report: PipelineReport) -> Dict[str, Any]:
        """Convert PipelineReport to dictionary for JSON serialization."""
        return {
            'report_id': report.report_id,
            'generation_time': report.generation_time.isoformat(),
            'executive_summary': report.executive_summary,
            'validation_report': report.validation_report,
            'preprocessing_report': report.preprocessing_report,
            'splitting_report': report.splitting_report,
            'deep_feature_report': report.deep_feature_report,
            'forensic_feature_report': report.forensic_feature_report,
            'feature_validation_report': report.feature_validation_report,
            'quality_report': report.quality_report,
            'performance_analysis': report.performance_analysis,
            'recommendations': report.recommendations
        }
    
    def _generate_html_report(self, report: PipelineReport) -> str:
        """Generate HTML report with styling and interactive elements."""
        html_template = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{self.config.report_title}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .header {{ text-align: center; border-bottom: 2px solid #007bff; padding-bottom: 20px; margin-bottom: 30px; }}
        .section {{ margin-bottom: 30px; }}
        .section h2 {{ color: #007bff; border-bottom: 1px solid #dee2e6; padding-bottom: 10px; }}
        .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin: 20px 0; }}
        .metric-card {{ background: #f8f9fa; padding: 15px; border-radius: 5px; border-left: 4px solid #007bff; }}
        .metric-value {{ font-size: 24px; font-weight: bold; color: #007bff; }}
        .metric-label {{ color: #6c757d; font-size: 14px; }}
        .success {{ color: #28a745; }}
        .warning {{ color: #ffc107; }}
        .danger {{ color: #dc3545; }}
        .table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        .table th, .table td {{ padding: 12px; text-align: left; border-bottom: 1px solid #dee2e6; }}
        .table th {{ background-color: #f8f9fa; font-weight: bold; }}
        .recommendations {{ background: #e7f3ff; padding: 20px; border-radius: 5px; border-left: 4px solid #007bff; }}
        .recommendation-item {{ margin: 10px 0; padding: 10px; background: white; border-radius: 3px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{self.config.report_title}</h1>
            <p><strong>{self.config.company_name}</strong> - {self.config.project_name}</p>
            <p>Generated: {report.generation_time.strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p>Report ID: {report.report_id}</p>
        </div>
        
        {self._generate_executive_summary_html(report)}
        {self._generate_component_reports_html(report)}
        {self._generate_performance_analysis_html(report)}
        {self._generate_recommendations_html(report)}
    </div>
</body>
</html>
        """
        
        return html_template
    
    def _generate_executive_summary_html(self, report: PipelineReport) -> str:
        """Generate HTML for executive summary section."""
        if not report.executive_summary:
            return ""
        
        summary = report.executive_summary
        overview = summary.get('pipeline_overview', {})
        
        # Determine status color
        assessment = summary.get('overall_assessment', 'Unknown')
        status_class = {
            'Excellent': 'success',
            'Good': 'success', 
            'Fair': 'warning',
            'Poor': 'danger',
            'Critical': 'danger'
        }.get(assessment, '')
        
        html = f"""
        <div class="section">
            <h2>Executive Summary</h2>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value {status_class}">{assessment}</div>
                    <div class="metric-label">Overall Assessment</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{overview.get('total_items_processed', 0)}</div>
                    <div class="metric-label">Total Items Processed</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{overview.get('overall_success_rate', '0%')}</div>
                    <div class="metric-label">Overall Success Rate</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{overview.get('total_processing_time', '0s')}</div>
                    <div class="metric-label">Total Processing Time</div>
                </div>
            </div>
        """
        
        # Add success indicators and concerns
        if summary.get('success_indicators'):
            html += "<h3>Success Indicators</h3><ul>"
            for indicator in summary['success_indicators']:
                html += f"<li class='success'>{indicator}</li>"
            html += "</ul>"
        
        if summary.get('areas_of_concern'):
            html += "<h3>Areas of Concern</h3><ul>"
            for concern in summary['areas_of_concern']:
                html += f"<li class='danger'>{concern}</li>"
            html += "</ul>"
        
        html += "</div>"
        return html
    
    def _generate_component_reports_html(self, report: PipelineReport) -> str:
        """Generate HTML for individual component reports."""
        html = '<div class="section"><h2>Component Reports</h2>'
        
        components = [
            ('Image Validation', report.validation_report),
            ('Image Preprocessing', report.preprocessing_report),
            ('Dataset Splitting', report.splitting_report),
            ('Deep Feature Extraction', report.deep_feature_report),
            ('Forensic Feature Extraction', report.forensic_feature_report),
            ('Feature Validation', report.feature_validation_report),
            ('Data Quality Assessment', report.quality_report)
        ]
        
        for component_name, component_report in components:
            if component_report and 'summary' in component_report:
                summary = component_report['summary']
                
                html += f"""
                <div class="metric-card">
                    <h3>{component_name}</h3>
                    <table class="table">
                """
                
                for key, value in summary.items():
                    html += f"<tr><td>{key.replace('_', ' ').title()}</td><td>{value}</td></tr>"
                
                html += "</table></div>"
        
        html += "</div>"
        return html
    
    def _generate_performance_analysis_html(self, report: PipelineReport) -> str:
        """Generate HTML for performance analysis section."""
        if not report.performance_analysis:
            return ""
        
        analysis = report.performance_analysis
        
        html = '<div class="section"><h2>Performance Analysis</h2>'
        
        # Processing times
        if 'processing_times' in analysis:
            html += "<h3>Processing Times by Component</h3><table class='table'>"
            html += "<tr><th>Component</th><th>Processing Time</th></tr>"
            
            for component, time_val in analysis['processing_times'].items():
                html += f"<tr><td>{component.replace('_', ' ').title()}</td><td>{time_val:.2f}s</td></tr>"
            
            html += "</table>"
        
        # Bottleneck analysis
        if 'bottleneck_analysis' in analysis:
            bottleneck = analysis['bottleneck_analysis']
            if 'slowest_component' in bottleneck:
                slowest = bottleneck['slowest_component']
                html += f"""
                <h3>Bottleneck Analysis</h3>
                <div class="metric-card">
                    <p><strong>Slowest Component:</strong> {slowest['name'].replace('_', ' ').title()}</p>
                    <p><strong>Time:</strong> {slowest['time']}</p>
                    <p><strong>Percentage of Total:</strong> {slowest['percentage_of_total']}</p>
                </div>
                """
        
        html += "</div>"
        return html
    
    def _generate_recommendations_html(self, report: PipelineReport) -> str:
        """Generate HTML for recommendations section."""
        if not report.recommendations:
            return ""
        
        html = """
        <div class="section">
            <h2>Recommendations</h2>
            <div class="recommendations">
        """
        
        for i, recommendation in enumerate(report.recommendations, 1):
            html += f'<div class="recommendation-item">{i}. {recommendation}</div>'
        
        html += "</div></div>"
        return html    
  
  def _generate_csv_reports(self, report: PipelineReport, csv_dir: Path) -> Dict[str, Path]:
        """Generate CSV files for different report sections."""
        csv_files = {}
        
        try:
            # Executive summary CSV
            if report.executive_summary:
                exec_path = csv_dir / "executive_summary.csv"
                exec_data = []
                
                if 'pipeline_overview' in report.executive_summary:
                    overview = report.executive_summary['pipeline_overview']
                    for key, value in overview.items():
                        exec_data.append({'Metric': key.replace('_', ' ').title(), 'Value': value})
                
                if exec_data:
                    df = pd.DataFrame(exec_data)
                    df.to_csv(exec_path, index=False)
                    csv_files['executive_summary'] = exec_path
            
            # Component summaries CSV
            components_data = []
            for component_name, component_report in [
                ('validation', report.validation_report),
                ('preprocessing', report.preprocessing_report),
                ('deep_features', report.deep_feature_report),
                ('forensic_features', report.forensic_feature_report),
                ('feature_validation', report.feature_validation_report),
                ('quality', report.quality_report)
            ]:
                if component_report and 'summary' in component_report:
                    summary = component_report['summary']
                    row = {'Component': component_name.replace('_', ' ').title()}
                    row.update(summary)
                    components_data.append(row)
            
            if components_data:
                comp_path = csv_dir / "component_summaries.csv"
                df = pd.DataFrame(components_data)
                df.to_csv(comp_path, index=False)
                csv_files['component_summaries'] = comp_path
            
            # Performance analysis CSV
            if report.performance_analysis and 'processing_times' in report.performance_analysis:
                perf_path = csv_dir / "performance_analysis.csv"
                perf_data = []
                
                for component, time_val in report.performance_analysis['processing_times'].items():
                    perf_data.append({
                        'Component': component.replace('_', ' ').title(),
                        'Processing_Time_Seconds': time_val
                    })
                
                if perf_data:
                    df = pd.DataFrame(perf_data)
                    df.to_csv(perf_path, index=False)
                    csv_files['performance_analysis'] = perf_path
            
            # Recommendations CSV
            if report.recommendations:
                rec_path = csv_dir / "recommendations.csv"
                rec_data = [{'Recommendation_ID': i+1, 'Recommendation': rec} 
                           for i, rec in enumerate(report.recommendations)]
                
                df = pd.DataFrame(rec_data)
                df.to_csv(rec_path, index=False)
                csv_files['recommendations'] = rec_path
            
            logger.info(f"Generated {len(csv_files)} CSV files in {csv_dir}")
            
        except Exception as e:
            logger.warning(f"Error generating CSV reports: {e}")
            csv_files['error'] = str(e)
        
        return csv_files
    
    def _generate_pdf_report(self, report: PipelineReport, pdf_path: Path) -> None:
        """Generate PDF report with visualizations."""
        if not VISUALIZATION_AVAILABLE:
            logger.warning("Visualization libraries not available for PDF generation")
            return
        
        try:
            with PdfPages(pdf_path) as pdf:
                # Title page
                fig, ax = plt.subplots(figsize=self.config.figure_size)
                ax.text(0.5, 0.7, self.config.report_title, 
                       horizontalalignment='center', fontsize=24, fontweight='bold')
                ax.text(0.5, 0.6, f"{self.config.company_name}", 
                       horizontalalignment='center', fontsize=16)
                ax.text(0.5, 0.5, f"{self.config.project_name}", 
                       horizontalalignment='center', fontsize=14)
                ax.text(0.5, 0.4, f"Generated: {report.generation_time.strftime('%Y-%m-%d %H:%M:%S')}", 
                       horizontalalignment='center', fontsize=12)
                ax.text(0.5, 0.3, f"Report ID: {report.report_id}", 
                       horizontalalignment='center', fontsize=10)
                ax.axis('off')
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)
                
                # Executive summary visualization
                if report.executive_summary and 'key_metrics' in report.executive_summary:
                    self._add_executive_summary_plots(pdf, report)
                
                # Component performance comparison
                self._add_component_performance_plots(pdf, report)
                
                # Performance analysis plots
                if report.performance_analysis:
                    self._add_performance_analysis_plots(pdf, report)
                
                # Quality analysis plots
                if report.quality_report:
                    self._add_quality_analysis_plots(pdf, report)
            
            logger.info(f"PDF report generated successfully: {pdf_path}")
            
        except Exception as e:
            logger.error(f"Error generating PDF report: {e}")
    
    def _add_executive_summary_plots(self, pdf: PdfPages, report: PipelineReport) -> None:
        """Add executive summary visualizations to PDF."""
        try:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=self.config.figure_size)
            fig.suptitle('Executive Summary Dashboard', fontsize=16, fontweight='bold')
            
            # Component success rates
            if 'key_metrics' in report.executive_summary and 'component_summaries' in report.executive_summary['key_metrics']:
                summaries = report.executive_summary['key_metrics']['component_summaries']
                components = [s['component'] for s in summaries]
                success_rates = []
                
                for s in summaries:
                    rate_str = s.get('success_rate', '0%')
                    if rate_str.endswith('%'):
                        success_rates.append(float(rate_str[:-1]))
                    else:
                        success_rates.append(0)
                
                ax1.bar(components, success_rates, color='skyblue')
                ax1.set_title('Success Rates by Component')
                ax1.set_ylabel('Success Rate (%)')
                ax1.tick_params(axis='x', rotation=45)
                
                # Processing times
                times = []
                for s in summaries:
                    time_str = s.get('processing_time', '0s')
                    if time_str.endswith('s'):
                        times.append(float(time_str[:-1]))
                    else:
                        times.append(0)
                
                ax2.bar(components, times, color='lightcoral')
                ax2.set_title('Processing Times by Component')
                ax2.set_ylabel('Time (seconds)')
                ax2.tick_params(axis='x', rotation=45)
            
            # Overall assessment pie chart
            if 'overall_assessment' in report.executive_summary:
                assessment = report.executive_summary['overall_assessment']
                colors = {'Excellent': 'green', 'Good': 'lightgreen', 'Fair': 'yellow', 
                         'Poor': 'orange', 'Critical': 'red'}
                ax3.pie([1], labels=[assessment], colors=[colors.get(assessment, 'gray')], autopct='')
                ax3.set_title('Overall Assessment')
            
            # Success indicators vs concerns
            success_count = len(report.executive_summary.get('success_indicators', []))
            concern_count = len(report.executive_summary.get('areas_of_concern', []))
            
            ax4.bar(['Success Indicators', 'Areas of Concern'], [success_count, concern_count], 
                   color=['green', 'red'])
            ax4.set_title('Success Indicators vs Concerns')
            ax4.set_ylabel('Count')
            
            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            logger.warning(f"Error adding executive summary plots: {e}")
    
    def _add_component_performance_plots(self, pdf: PdfPages, report: PipelineReport) -> None:
        """Add component performance comparison plots to PDF."""
        try:
            # Collect data from all components
            component_data = []
            
            for component_name, component_report in [
                ('Validation', report.validation_report),
                ('Preprocessing', report.preprocessing_report),
                ('Deep Features', report.deep_feature_report),
                ('Forensic Features', report.forensic_feature_report),
                ('Feature Validation', report.feature_validation_report),
                ('Quality Assessment', report.quality_report)
            ]:
                if component_report and 'summary' in component_report:
                    summary = component_report['summary']
                    
                    # Extract metrics
                    total_items = 0
                    successful_items = 0
                    processing_time = 0.0
                    
                    # Try different field names
                    for total_field in ['total_images', 'total_datasets', 'total_feature_sets']:
                        if total_field in summary:
                            total_items = summary[total_field]
                            break
                    
                    for success_field in ['valid_images', 'successful_images', 'successful_extractions', 'valid_feature_sets']:
                        if success_field in summary:
                            successful_items = summary[success_field]
                            break
                    
                    for time_field in ['processing_time', 'total_processing_time']:
                        if time_field in summary:
                            time_str = summary[time_field]
                            if isinstance(time_str, str) and time_str.endswith('s'):
                                processing_time = float(time_str[:-1])
                            break
                    
                    success_rate = (successful_items / total_items * 100) if total_items > 0 else 0
                    throughput = total_items / processing_time if processing_time > 0 else 0
                    
                    component_data.append({
                        'component': component_name,
                        'total_items': total_items,
                        'successful_items': successful_items,
                        'success_rate': success_rate,
                        'processing_time': processing_time,
                        'throughput': throughput
                    })
            
            if component_data:
                fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=self.config.figure_size)
                fig.suptitle('Component Performance Analysis', fontsize=16, fontweight='bold')
                
                components = [d['component'] for d in component_data]
                
                # Success rates
                success_rates = [d['success_rate'] for d in component_data]
                ax1.bar(components, success_rates, color='lightblue')
                ax1.set_title('Success Rates by Component')
                ax1.set_ylabel('Success Rate (%)')
                ax1.tick_params(axis='x', rotation=45)
                
                # Processing times
                times = [d['processing_time'] for d in component_data]
                ax2.bar(components, times, color='lightcoral')
                ax2.set_title('Processing Times by Component')
                ax2.set_ylabel('Time (seconds)')
                ax2.tick_params(axis='x', rotation=45)
                
                # Throughput
                throughputs = [d['throughput'] for d in component_data]
                ax3.bar(components, throughputs, color='lightgreen')
                ax3.set_title('Throughput by Component')
                ax3.set_ylabel('Items per Second')
                ax3.tick_params(axis='x', rotation=45)
                
                # Total items processed
                total_items = [d['total_items'] for d in component_data]
                ax4.bar(components, total_items, color='gold')
                ax4.set_title('Total Items Processed')
                ax4.set_ylabel('Number of Items')
                ax4.tick_params(axis='x', rotation=45)
                
                plt.tight_layout()
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)
                
        except Exception as e:
            logger.warning(f"Error adding component performance plots: {e}")
    
    def _add_performance_analysis_plots(self, pdf: PdfPages, report: PipelineReport) -> None:
        """Add performance analysis plots to PDF."""
        try:
            if 'processing_times' not in report.performance_analysis:
                return
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.config.figure_size)
            fig.suptitle('Performance Analysis', fontsize=16, fontweight='bold')
            
            # Processing time distribution
            times = report.performance_analysis['processing_times']
            components = list(times.keys())
            time_values = list(times.values())
            
            ax1.pie(time_values, labels=components, autopct='%1.1f%%')
            ax1.set_title('Processing Time Distribution')
            
            # Throughput analysis
            if 'throughput_analysis' in report.performance_analysis:
                throughput = report.performance_analysis['throughput_analysis']
                if 'items_per_second' in throughput:
                    throughput_data = throughput['items_per_second']
                    ax2.bar(throughput_data.keys(), throughput_data.values(), color='orange')
                    ax2.set_title('Throughput Analysis')
                    ax2.set_ylabel('Items per Second')
                    ax2.tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            logger.warning(f"Error adding performance analysis plots: {e}")
    
    def _add_quality_analysis_plots(self, pdf: PdfPages, report: PipelineReport) -> None:
        """Add quality analysis plots to PDF."""
        try:
            if 'quality_distribution' not in report.quality_report:
                return
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.config.figure_size)
            fig.suptitle('Quality Analysis', fontsize=16, fontweight='bold')
            
            # Quality distribution
            quality_dist = report.quality_report['quality_distribution']
            levels = list(quality_dist.keys())
            counts = list(quality_dist.values())
            
            colors = {'EXCELLENT': 'green', 'GOOD': 'lightgreen', 'FAIR': 'yellow', 
                     'POOR': 'orange', 'CRITICAL': 'red'}
            bar_colors = [colors.get(level.upper(), 'gray') for level in levels]
            
            ax1.bar(levels, counts, color=bar_colors)
            ax1.set_title('Quality Level Distribution')
            ax1.set_ylabel('Number of Items')
            ax1.tick_params(axis='x', rotation=45)
            
            # Quality scores
            if 'detailed_metrics' in report.quality_report and 'average_scores' in report.quality_report['detailed_metrics']:
                scores = report.quality_report['detailed_metrics']['average_scores']
                score_names = list(scores.keys())
                score_values = list(scores.values())
                
                ax2.bar(score_names, score_values, color='skyblue')
                ax2.set_title('Average Quality Scores')
                ax2.set_ylabel('Score')
                ax2.set_ylim(0, 1)
                ax2.tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            logger.warning(f"Error adding quality analysis plots: {e}")


# Convenience functions
def generate_pipeline_report(validation_results=None, preprocessing_results=None, 
                           splitting_results=None, deep_feature_results=None,
                           forensic_feature_results=None, feature_validation_results=None,
                           quality_results=None, output_dir="reports",
                           config: Optional[ReportConfig] = None) -> PipelineReport:
    """
    Convenience function to generate a comprehensive pipeline report.
    
    Args:
        validation_results: Tuple of (results, stats) from image validation
        preprocessing_results: Tuple of (results, stats) from preprocessing
        splitting_results: Results from dataset splitting
        deep_feature_results: Tuple of (results, stats) from deep feature extraction
        forensic_feature_results: Tuple of (results, stats) from forensic feature extraction
        feature_validation_results: Tuple of (results, stats) from feature validation
        quality_results: Tuple of (results, stats) from quality assessment
        output_dir: Directory to save generated reports
        config: Optional ReportConfig for customization
        
    Returns:
        PipelineReport with all generated content and file paths
    """
    generator = ReportGenerator(config)
    return generator.generate_comprehensive_report(
        validation_results=validation_results,
        preprocessing_results=preprocessing_results,
        splitting_results=splitting_results,
        deep_feature_results=deep_feature_results,
        forensic_feature_results=forensic_feature_results,
        feature_validation_results=feature_validation_results,
        quality_results=quality_results,
        output_dir=output_dir
    )


def create_report_generator(include_visualizations: bool = True,
                          generate_pdf: bool = True,
                          company_name: str = "AI Detection Pipeline",
                          **kwargs) -> ReportGenerator:
    """
    Factory function to create a ReportGenerator with common configurations.
    
    Args:
        include_visualizations: Whether to include visualizations
        generate_pdf: Whether to generate PDF reports
        company_name: Company name for branding
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured ReportGenerator instance
    """
    config = ReportConfig(
        include_visualizations=include_visualizations,
        generate_pdf=generate_pdf,
        company_name=company_name,
        **kwargs
    )
    
    return ReportGenerator(config)