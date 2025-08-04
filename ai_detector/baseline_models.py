#!/usr/bin/env python3
"""
Baseline Model Training for AI Detection Pipeline
Tests multiple algorithms and feature types for performance comparison
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ XGBoost not available: {e}")
    XGBOOST_AVAILABLE = False
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import time
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class BaselineModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.scalers = {}
        
    def load_data(self):
        """Load all feature datasets"""
        print("📥 Loading feature datasets...")
        
        # Load individual feature types
        base_path = Path(__file__).parent
        deep_data = np.load(base_path / 'features/deep_learning/deep_features.npz', allow_pickle=True)
        forensic_data = np.load(base_path / 'features/forensic/forensic_features.npz', allow_pickle=True)
        ultimate_data = np.load(base_path / 'features/fusion/ultimate_features.npz', allow_pickle=True)
        
        # Extract basic features from ultimate dataset (first 37 features)
        basic_features = ultimate_data['features'][:, :37]
        
        self.datasets = {
            'basic': {
                'features': basic_features,
                'labels': ultimate_data['labels'],
                'feature_names': ultimate_data['feature_names'][:37]
            },
            'forensic': {
                'features': forensic_data['features'],
                'labels': forensic_data['labels'],
                'feature_names': forensic_data['feature_names']
            },
            'deep': {
                'features': deep_data['features'],
                'labels': deep_data['labels'],
                'feature_names': deep_data['feature_names']
            },
            'ultimate': {
                'features': ultimate_data['features'],
                'labels': ultimate_data['labels'],
                'feature_names': ultimate_data['feature_names']
            }
        }
        
        print(f"✅ Loaded datasets:")
        for name, data in self.datasets.items():
            print(f"  {name}: {data['features'].shape[0]} samples, {data['features'].shape[1]} features")
    
    def prepare_models(self):
        """Initialize baseline models"""
        print("\n🤖 Preparing baseline models...")
        
        self.models = {
            'logistic': LogisticRegression(
                random_state=42, 
                max_iter=1000,
                class_weight='balanced'
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'svm': SVC(
                kernel='rbf',
                random_state=42,
                class_weight='balanced',
                probability=True
            )
        }
        
        # Add XGBoost if available
        if XGBOOST_AVAILABLE:
            self.models['xgboost'] = xgb.XGBClassifier(
                random_state=42,
                eval_metric='logloss',
                n_jobs=-1,
                verbosity=0  # Reduce XGBoost output
            )
        
        print(f"✅ Prepared {len(self.models)} baseline models")
        
        # Estimate total training time
        total_combinations = len(self.datasets) * len(self.models)
        print(f"📊 Total model-dataset combinations: {total_combinations}")
        print(f"⏱️  Estimated training time: 8-12 minutes (varies by feature count)")
    
    def train_and_evaluate(self, dataset_name, features, labels):
        """Train and evaluate all models on a specific dataset"""
        print(f"\n🎯 Training models on {dataset_name} features...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers[dataset_name] = scaler
        
        dataset_results = {}
        
        for model_name, model in self.models.items():
            print(f"  Training {model_name}...")
            start_time = time.time()
            
            try:
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                
                # Cross-validation
                cv_scores = cross_val_score(
                    model, X_train_scaled, y_train, 
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                    scoring='accuracy'
                )
                
                # Calculate metrics
                test_accuracy = (y_pred == y_test).mean()
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                
                training_time = time.time() - start_time
                
                dataset_results[model_name] = {
                    'test_accuracy': test_accuracy,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'roc_auc': roc_auc,
                    'training_time': training_time,
                    'y_test': y_test,
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba
                }
                
                print(f"    ✅ Accuracy: {test_accuracy:.3f}, ROC-AUC: {roc_auc:.3f}, Time: {training_time:.1f}s")
                
            except Exception as e:
                print(f"    ❌ Failed: {str(e)}")
                dataset_results[model_name] = {'error': str(e)}
        
        return dataset_results
    
    def train_and_evaluate_with_progress(self, dataset_name, features, labels, pbar):
        """Train and evaluate all models on a specific dataset with progress tracking"""
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers[dataset_name] = scaler
        
        dataset_results = {}
        
        for model_name, model in self.models.items():
            pbar.set_postfix_str(f"{dataset_name} → {model_name}")
            start_time = time.time()
            
            try:
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                
                # Cross-validation
                cv_scores = cross_val_score(
                    model, X_train_scaled, y_train, 
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                    scoring='accuracy'
                )
                
                # Calculate metrics
                test_accuracy = (y_pred == y_test).mean()
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                
                training_time = time.time() - start_time
                
                dataset_results[model_name] = {
                    'test_accuracy': test_accuracy,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'roc_auc': roc_auc,
                    'training_time': training_time,
                    'y_test': y_test,
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba
                }
                
                # Update progress bar
                pbar.update(1)
                pbar.set_postfix_str(f"✅ {model_name}: {test_accuracy:.3f} acc, {roc_auc:.3f} auc")
                
            except Exception as e:
                dataset_results[model_name] = {'error': str(e)}
                pbar.update(1)
                pbar.set_postfix_str(f"❌ {model_name}: Failed")
        
        return dataset_results
    
    def run_comprehensive_evaluation(self):
        """Run evaluation on all datasets and models"""
        print("\n🚀 Starting comprehensive baseline evaluation...")
        
        self.results = {}
        
        # Calculate total combinations for progress tracking
        total_combinations = len(self.datasets) * len(self.models)
        
        with tqdm(total=total_combinations, desc="🎯 Training Progress", 
                 bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
            
            for dataset_name, dataset in self.datasets.items():
                features = dataset['features']
                labels = dataset['labels']
                
                pbar.set_description(f"🎯 Training on {dataset_name} features")
                
                self.results[dataset_name] = self.train_and_evaluate_with_progress(
                    dataset_name, features, labels, pbar
                )
    
    def generate_performance_summary(self):
        """Generate performance summary table"""
        print("\n📊 BASELINE MODEL PERFORMANCE SUMMARY")
        print("=" * 80)
        
        # Create summary DataFrame
        summary_data = []
        
        for dataset_name, dataset_results in self.results.items():
            for model_name, metrics in dataset_results.items():
                if 'error' not in metrics:
                    summary_data.append({
                        'Dataset': dataset_name,
                        'Model': model_name,
                        'Test Accuracy': f"{metrics['test_accuracy']:.3f}",
                        'CV Mean': f"{metrics['cv_mean']:.3f}",
                        'CV Std': f"{metrics['cv_std']:.3f}",
                        'ROC-AUC': f"{metrics['roc_auc']:.3f}",
                        'Time (s)': f"{metrics['training_time']:.1f}"
                    })
        
        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))
        
        return summary_df
    
    def find_best_performers(self):
        """Identify best performing models"""
        print("\n🏆 BEST PERFORMING MODELS")
        print("=" * 50)
        
        best_overall = {'accuracy': 0, 'dataset': '', 'model': ''}
        best_by_dataset = {}
        
        for dataset_name, dataset_results in self.results.items():
            best_for_dataset = {'accuracy': 0, 'model': ''}
            
            for model_name, metrics in dataset_results.items():
                if 'error' not in metrics:
                    accuracy = metrics['test_accuracy']
                    
                    if accuracy > best_for_dataset['accuracy']:
                        best_for_dataset = {
                            'accuracy': accuracy,
                            'model': model_name,
                            'roc_auc': metrics['roc_auc']
                        }
                    
                    if accuracy > best_overall['accuracy']:
                        best_overall = {
                            'accuracy': accuracy,
                            'dataset': dataset_name,
                            'model': model_name,
                            'roc_auc': metrics['roc_auc']
                        }
            
            best_by_dataset[dataset_name] = best_for_dataset
        
        print(f"🥇 Overall Best: {best_overall['model']} on {best_overall['dataset']}")
        print(f"   Accuracy: {best_overall['accuracy']:.3f}, ROC-AUC: {best_overall['roc_auc']:.3f}")
        
        print(f"\n📈 Best by Dataset:")
        for dataset, best in best_by_dataset.items():
            print(f"  {dataset}: {best['model']} (Acc: {best['accuracy']:.3f}, AUC: {best['roc_auc']:.3f})")
        
        return best_overall, best_by_dataset
    
    def analyze_feature_type_performance(self):
        """Analyze which feature types perform best"""
        print("\n🔍 FEATURE TYPE ANALYSIS")
        print("=" * 40)
        
        # Get best accuracy for each feature type
        feature_performance = {}
        
        for dataset_name, dataset_results in self.results.items():
            best_acc = 0
            best_model = ""
            
            for model_name, metrics in dataset_results.items():
                if 'error' not in metrics and metrics['test_accuracy'] > best_acc:
                    best_acc = metrics['test_accuracy']
                    best_model = model_name
            
            feature_performance[dataset_name] = {
                'best_accuracy': best_acc,
                'best_model': best_model,
                'feature_count': self.datasets[dataset_name]['features'].shape[1]
            }
        
        # Sort by performance
        sorted_features = sorted(
            feature_performance.items(), 
            key=lambda x: x[1]['best_accuracy'], 
            reverse=True
        )
        
        print("Feature Type Ranking (by best accuracy):")
        for i, (dataset_name, perf) in enumerate(sorted_features, 1):
            print(f"  {i}. {dataset_name}: {perf['best_accuracy']:.3f} "
                  f"({perf['feature_count']} features, {perf['best_model']})")
        
        return feature_performance
    
    def save_results(self):
        """Save results to files"""
        print("\n💾 Saving results...")
        
        # Create results directory
        base_path = Path(__file__).parent
        results_dir = base_path / 'results/baseline_models'
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save summary
        summary_df = self.generate_performance_summary()
        summary_df.to_csv(results_dir / 'baseline_summary.csv', index=False)
        
        # Save detailed results
        import pickle
        with open(results_dir / 'baseline_results.pkl', 'wb') as f:
            pickle.dump(self.results, f)
        
        print(f"✅ Results saved to {results_dir}")

def main():
    """Main baseline evaluation pipeline"""
    print("🚀 AI Detection Pipeline - Baseline Model Training")
    print("=" * 60)
    
    trainer = BaselineModelTrainer()
    
    try:
        # Load data and prepare models
        trainer.load_data()
        trainer.prepare_models()
        
        # Run comprehensive evaluation
        trainer.run_comprehensive_evaluation()
        
        # Generate analysis
        trainer.generate_performance_summary()
        best_overall, best_by_dataset = trainer.find_best_performers()
        trainer.analyze_feature_type_performance()
        
        # Save results
        trainer.save_results()
        
        print("\n🎯 KEY INSIGHTS:")
        print("✅ Baseline models successfully trained and evaluated")
        print("✅ Feature type performance comparison completed")
        print("✅ Results saved for further analysis")
        
        print("\n🚀 NEXT STEPS:")
        print("1. Analyze detailed results in results/baseline_models/")
        print("2. Focus on best performing feature types")
        print("3. Implement hyperparameter optimization")
        print("4. Consider ensemble methods")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during baseline training: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)