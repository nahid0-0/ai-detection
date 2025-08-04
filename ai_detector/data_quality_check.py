#!/usr/bin/env python3
"""
Data Quality Validation Script for AI Detection Pipeline
Validates extracted features before model training
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def load_feature_data():
    """Load all feature datasets and return combined information"""
    print("🔍 Loading feature datasets...")
    
    # Load all three feature files
    deep_data = np.load('features/deep_learning/deep_features.npz', allow_pickle=True)
    forensic_data = np.load('features/forensic/forensic_features.npz', allow_pickle=True)
    ultimate_data = np.load('features/fusion/ultimate_features.npz', allow_pickle=True)
    
    return {
        'deep': deep_data,
        'forensic': forensic_data,
        'ultimate': ultimate_data
    }

def validate_data_consistency(data_dict):
    """Validate consistency across all datasets"""
    print("\n📊 Validating data consistency...")
    
    deep = data_dict['deep']
    forensic = data_dict['forensic']
    ultimate = data_dict['ultimate']
    
    # Check sample counts
    deep_samples = deep['features'].shape[0]
    forensic_samples = forensic['features'].shape[0]
    ultimate_samples = ultimate['features'].shape[0]
    
    print(f"Sample counts:")
    print(f"  Deep learning: {deep_samples}")
    print(f"  Forensic: {forensic_samples}")
    print(f"  Ultimate: {ultimate_samples}")
    
    consistency_issues = []
    
    if not (deep_samples == forensic_samples == ultimate_samples):
        consistency_issues.append("❌ Sample count mismatch across datasets")
    else:
        print("✅ Sample counts consistent across all datasets")
    
    # Check label consistency
    if not np.array_equal(deep['labels'], forensic['labels']):
        consistency_issues.append("❌ Label mismatch between deep and forensic datasets")
    
    if not np.array_equal(deep['labels'], ultimate['labels']):
        consistency_issues.append("❌ Label mismatch between deep and ultimate datasets")
    
    if len(consistency_issues) == 0:
        print("✅ Labels consistent across all datasets")
    
    # Check path consistency
    if not np.array_equal(deep['paths'], forensic['paths']):
        consistency_issues.append("❌ Path mismatch between deep and forensic datasets")
    
    if not np.array_equal(deep['paths'], ultimate['paths']):
        consistency_issues.append("❌ Path mismatch between deep and ultimate datasets")
    
    if len(consistency_issues) == 0:
        print("✅ File paths consistent across all datasets")
    
    return consistency_issues

def check_feature_quality(data_dict):
    """Check for data quality issues in features"""
    print("\n🔬 Checking feature quality...")
    
    quality_issues = []
    
    for dataset_name, dataset in data_dict.items():
        features = dataset['features']
        print(f"\n{dataset_name.upper()} Features:")
        print(f"  Shape: {features.shape}")
        print(f"  Data type: {features.dtype}")
        
        # Check for NaN values
        nan_count = np.isnan(features).sum()
        if nan_count > 0:
            quality_issues.append(f"❌ {dataset_name}: {nan_count} NaN values found")
            print(f"  ❌ NaN values: {nan_count}")
        else:
            print(f"  ✅ No NaN values")
        
        # Check for infinite values
        inf_count = np.isinf(features).sum()
        if inf_count > 0:
            quality_issues.append(f"❌ {dataset_name}: {inf_count} infinite values found")
            print(f"  ❌ Infinite values: {inf_count}")
        else:
            print(f"  ✅ No infinite values")
        
        # Check feature ranges
        feature_min = np.min(features)
        feature_max = np.max(features)
        feature_mean = np.mean(features)
        feature_std = np.std(features)
        
        print(f"  📊 Range: [{feature_min:.4f}, {feature_max:.4f}]")
        print(f"  📊 Mean: {feature_mean:.4f}, Std: {feature_std:.4f}")
        
        # Check for constant features (zero variance)
        feature_vars = np.var(features, axis=0)
        zero_var_count = np.sum(feature_vars == 0)
        if zero_var_count > 0:
            quality_issues.append(f"⚠️ {dataset_name}: {zero_var_count} constant features (zero variance)")
            print(f"  ⚠️ Constant features: {zero_var_count}")
        else:
            print(f"  ✅ No constant features")
        
        # Check for very low variance features
        low_var_threshold = 1e-6
        low_var_count = np.sum(feature_vars < low_var_threshold)
        if low_var_count > 0:
            print(f"  ⚠️ Very low variance features: {low_var_count}")
    
    return quality_issues

def analyze_class_distribution(data_dict):
    """Analyze class distribution and balance"""
    print("\n📈 Analyzing class distribution...")
    
    labels = data_dict['ultimate']['labels']
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    print(f"Class distribution:")
    for label, count in zip(unique_labels, counts):
        class_name = "AI Generated" if label == 1 else "Real"
        percentage = (count / len(labels)) * 100
        print(f"  {class_name} (label {label}): {count} samples ({percentage:.1f}%)")
    
    # Calculate class imbalance ratio
    imbalance_ratio = max(counts) / min(counts)
    print(f"Class imbalance ratio: {imbalance_ratio:.2f}")
    
    if imbalance_ratio > 2.0:
        print("⚠️ Significant class imbalance detected - consider balancing techniques")
    else:
        print("✅ Class distribution is reasonably balanced")
    
    return {
        'labels': unique_labels,
        'counts': counts,
        'imbalance_ratio': imbalance_ratio
    }

def check_feature_correlations(data_dict):
    """Check for highly correlated features"""
    print("\n🔗 Checking feature correlations...")
    
    features = data_dict['ultimate']['features']
    
    # Sample correlation check (full correlation matrix would be too large)
    print(f"Feature matrix shape: {features.shape}")
    
    # Check correlation for a subset of features
    if features.shape[1] > 1000:
        print("⚠️ Large feature set - sampling 1000 features for correlation analysis")
        sample_indices = np.random.choice(features.shape[1], 1000, replace=False)
        sample_features = features[:, sample_indices]
    else:
        sample_features = features
    
    # Calculate correlation matrix
    corr_matrix = np.corrcoef(sample_features.T)
    
    # Find highly correlated pairs
    high_corr_threshold = 0.95
    high_corr_pairs = []
    
    for i in range(corr_matrix.shape[0]):
        for j in range(i+1, corr_matrix.shape[1]):
            if abs(corr_matrix[i, j]) > high_corr_threshold:
                high_corr_pairs.append((i, j, corr_matrix[i, j]))
    
    print(f"Highly correlated feature pairs (|r| > {high_corr_threshold}): {len(high_corr_pairs)}")
    
    if len(high_corr_pairs) > 0:
        print("⚠️ High correlation detected - consider feature selection")
        # Show first few pairs
        for i, (idx1, idx2, corr) in enumerate(high_corr_pairs[:5]):
            print(f"  Features {idx1}-{idx2}: r = {corr:.3f}")
        if len(high_corr_pairs) > 5:
            print(f"  ... and {len(high_corr_pairs) - 5} more pairs")
    else:
        print("✅ No highly correlated features detected")

def generate_summary_report(consistency_issues, quality_issues, class_info):
    """Generate final summary report"""
    print("\n" + "="*60)
    print("📋 DATA QUALITY VALIDATION SUMMARY")
    print("="*60)
    
    total_issues = len(consistency_issues) + len(quality_issues)
    
    if total_issues == 0:
        print("🎉 EXCELLENT! No critical data quality issues found.")
        print("✅ Your dataset is ready for machine learning!")
    else:
        print(f"⚠️ Found {total_issues} data quality issues:")
        
        if consistency_issues:
            print("\n🔍 Consistency Issues:")
            for issue in consistency_issues:
                print(f"  {issue}")
        
        if quality_issues:
            print("\n🔬 Quality Issues:")
            for issue in quality_issues:
                print(f"  {issue}")
    
    print(f"\n📊 Dataset Summary:")
    print(f"  Total samples: {class_info['counts'].sum()}")
    print(f"  Classes: {len(class_info['labels'])}")
    print(f"  Class balance ratio: {class_info['imbalance_ratio']:.2f}")
    
    print(f"\n🎯 Recommendations:")
    if total_issues == 0:
        print("  ✅ Proceed with baseline model training")
        print("  ✅ Consider feature selection for efficiency")
        print("  ✅ Use stratified cross-validation")
    else:
        print("  🔧 Fix identified issues before training")
        print("  🔧 Consider data preprocessing steps")
        print("  🔧 Validate fixes with this script")
    
    return total_issues == 0

def main():
    """Main data quality validation pipeline"""
    print("🚀 AI Detection Pipeline - Data Quality Validation")
    print("="*60)
    
    try:
        # Load data
        data_dict = load_feature_data()
        
        # Run validation checks
        consistency_issues = validate_data_consistency(data_dict)
        quality_issues = check_feature_quality(data_dict)
        class_info = analyze_class_distribution(data_dict)
        check_feature_correlations(data_dict)
        
        # Generate summary
        is_ready = generate_summary_report(consistency_issues, quality_issues, class_info)
        
        if is_ready:
            print("\n🎯 Next Steps:")
            print("  1. Run baseline model training")
            print("  2. Compare feature type performance")
            print("  3. Implement comprehensive evaluation")
            
        return is_ready
        
    except Exception as e:
        print(f"❌ Error during validation: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)