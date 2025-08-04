#!/usr/bin/env python3
"""
Hyperparameter Optimization for AI Detection Pipeline
Optimizes the best performing models to achieve maximum accuracy
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb
from pathlib import Path
import time
import pickle
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class HyperparameterOptimizer:
    def __init__(self):
        self.best_models = {}
        self.optimization_results = {}
        self.scalers = {}
        
    def load_data(self):
        """Load the best performing feature datasets"""
        print("📥 Loading feature datasets for optimization...")
        
        base_path = Path(__file__).parent
        
        # Load the top performing datasets based on baseline results
        deep_data = np.load(base_path / 'features/deep_learning/deep_features.npz', allow_pickle=True)
        ultimate_data = np.load(base_path / 'features/fusion/ultimate_features.npz', allow_pickle=True)
        
        self.datasets = {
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
        
        print(f"✅ Loaded datasets for optimization:")
        for name, data in self.datasets.items():
            print(f"  {name}: {data['features'].shape[0]} samples, {data['features'].shape[1]} features")
    
    def define_parameter_grids(self):
        """Define hyperparameter search spaces for each model"""
        print("\n🎯 Defining hyperparameter search spaces...")
        
        self.param_grids = {
            'svm': {
                'C': [1, 10, 100],  # Reduced from 4 to 3 values
                'gamma': ['scale', 0.01, 0.1],  # Reduced from 6 to 3 values
                'kernel': ['rbf']  # Only RBF kernel (poly is very slow)
            },
            'xgboost': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 9, 12],
                'learning_rate': [0.01, 0.1, 0.2, 0.3],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1, 1],
                'reg_lambda': [1, 1.5, 2]
            },
            'random_forest': {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [10, 20, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None],
                'bootstrap': [True, False]
            },
            'logistic': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2', 'elasticnet'],
                'solver': ['liblinear', 'saga'],
                'l1_ratio': [0.1, 0.5, 0.7, 0.9]  # Only for elasticnet
            }
        }
        
        print(f"✅ Defined parameter grids for {len(self.param_grids)} models")
    
    def create_base_models(self):
        """Create base model instances"""
        self.base_models = {
            'svm': SVC(
                random_state=42,
                class_weight='balanced',
                probability=True
            ),
            'xgboost': xgb.XGBClassifier(
                random_state=42,
                eval_metric='logloss',
                n_jobs=-1,
                verbosity=0
            ),
            'random_forest': RandomForestClassifier(
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'logistic': LogisticRegression(
                random_state=42,
                class_weight='balanced',
                max_iter=1000
            )
        }
    
    def optimize_model(self, model_name, dataset_name, X_train, y_train, search_type='random'):
        """Optimize a single model using RandomizedSearchCV or GridSearchCV"""
        print(f"\n🔧 Optimizing {model_name} on {dataset_name} features...")
        
        base_model = self.base_models[model_name]
        param_grid = self.param_grids[model_name]
        
        # Choose search strategy
        if search_type == 'grid':
            search = GridSearchCV(
                base_model,
                param_grid,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring='roc_auc',
                n_jobs=-1,
                verbose=0
            )
        else:  # randomized search
            # Reduce iterations for SVM due to computational cost
            n_iter = 20 if model_name == 'svm' else 50
            search = RandomizedSearchCV(
                base_model,
                param_grid,
                n_iter=n_iter,
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),  # Reduced CV folds
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1,  # Show progress
                random_state=42
            )
        
        # Perform optimization
        start_time = time.time()
        search.fit(X_train, y_train)
        optimization_time = time.time() - start_time
        
        # Store results
        result = {
            'best_params': search.best_params_,
            'best_score': search.best_score_,
            'optimization_time': optimization_time,
            'best_estimator': search.best_estimator_
        }
        
        print(f"  ✅ Best CV Score: {search.best_score_:.4f}")
        print(f"  ⏱️  Optimization Time: {optimization_time:.1f}s")
        print(f"  🎯 Best Parameters: {search.best_params_}")
        
        return result
    
    def run_comprehensive_optimization(self):
        """Run hyperparameter optimization for all model-dataset combinations"""
        print("\n🚀 Starting comprehensive hyperparameter optimization...")
        
        # Focus on the best performing combinations from baseline
        priority_combinations = [
            ('svm', 'ultimate'),
            ('svm', 'deep'),
            ('xgboost', 'ultimate'),
            ('xgboost', 'deep')
        ]
        
        total_combinations = len(priority_combinations)
        
        with tqdm(total=total_combinations, desc="🎯 Optimization Progress") as pbar:
            
            for model_name, dataset_name in priority_combinations:
                pbar.set_description(f"🎯 Optimizing {model_name} on {dataset_name}")
                
                # Prepare data
                features = self.datasets[dataset_name]['features']
                labels = self.datasets[dataset_name]['labels']
                
                X_train, X_test, y_train, y_test = train_test_split(
                    features, labels, test_size=0.2, random_state=42, stratify=labels
                )
                
                # Scale features
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # Store scaler
                self.scalers[f"{model_name}_{dataset_name}"] = scaler
                
                # Optimize model
                try:
                    result = self.optimize_model(model_name, dataset_name, X_train_scaled, y_train)
                    
                    # Test optimized model
                    best_model = result['best_estimator']
                    y_pred = best_model.predict(X_test_scaled)
                    y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
                    
                    test_accuracy = (y_pred == y_test).mean()
                    test_roc_auc = roc_auc_score(y_test, y_pred_proba)
                    
                    result.update({
                        'test_accuracy': test_accuracy,
                        'test_roc_auc': test_roc_auc,
                        'y_test': y_test,
                        'y_pred': y_pred,
                        'y_pred_proba': y_pred_proba
                    })
                    
                    # Store result
                    if dataset_name not in self.optimization_results:
                        self.optimization_results[dataset_name] = {}
                    self.optimization_results[dataset_name][model_name] = result
                    
                    pbar.set_postfix_str(f"✅ {test_accuracy:.3f} acc, {test_roc_auc:.3f} auc")
                    
                except Exception as e:
                    print(f"    ❌ Optimization failed: {str(e)}")
                    pbar.set_postfix_str(f"❌ Failed")
                
                pbar.update(1)
    
    def compare_with_baseline(self):
        """Compare optimized results with baseline performance"""
        print("\n📊 OPTIMIZATION RESULTS COMPARISON")
        print("=" * 80)
        
        # Baseline results (from previous run)
        baseline_results = {
            'ultimate': {'svm': {'accuracy': 0.902, 'roc_auc': 0.940}},
            'deep': {'svm': {'accuracy': 0.900, 'roc_auc': 0.939}}
        }
        
        comparison_data = []
        
        for dataset_name, models in self.optimization_results.items():
            for model_name, result in models.items():
                baseline_acc = baseline_results.get(dataset_name, {}).get(model_name, {}).get('accuracy', 0)
                baseline_auc = baseline_results.get(dataset_name, {}).get(model_name, {}).get('roc_auc', 0)
                
                optimized_acc = result['test_accuracy']
                optimized_auc = result['test_roc_auc']
                
                acc_improvement = optimized_acc - baseline_acc
                auc_improvement = optimized_auc - baseline_auc
                
                comparison_data.append({
                    'Dataset': dataset_name,
                    'Model': model_name,
                    'Baseline Acc': f"{baseline_acc:.3f}",
                    'Optimized Acc': f"{optimized_acc:.3f}",
                    'Acc Gain': f"{acc_improvement:+.3f}",
                    'Baseline AUC': f"{baseline_auc:.3f}",
                    'Optimized AUC': f"{optimized_auc:.3f}",
                    'AUC Gain': f"{auc_improvement:+.3f}"
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        return comparison_df
    
    def find_best_optimized_model(self):
        """Identify the best optimized model"""
        print("\n🏆 BEST OPTIMIZED MODEL")
        print("=" * 50)
        
        best_model = {'accuracy': 0, 'dataset': '', 'model': '', 'params': {}}
        
        for dataset_name, models in self.optimization_results.items():
            for model_name, result in models.items():
                accuracy = result['test_accuracy']
                if accuracy > best_model['accuracy']:
                    best_model = {
                        'accuracy': accuracy,
                        'roc_auc': result['test_roc_auc'],
                        'dataset': dataset_name,
                        'model': model_name,
                        'params': result['best_params'],
                        'cv_score': result['best_score']
                    }
        
        print(f"🥇 Champion: {best_model['model']} on {best_model['dataset']} features")
        print(f"   Test Accuracy: {best_model['accuracy']:.4f}")
        print(f"   Test ROC-AUC: {best_model['roc_auc']:.4f}")
        print(f"   CV Score: {best_model['cv_score']:.4f}")
        print(f"   Best Parameters:")
        for param, value in best_model['params'].items():
            print(f"     {param}: {value}")
        
        return best_model
    
    def save_optimized_models(self):
        """Save optimized models and results"""
        print("\n💾 Saving optimized models...")
        
        base_path = Path(__file__).parent
        results_dir = base_path / 'results/optimized_models'
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save optimization results
        with open(results_dir / 'optimization_results.pkl', 'wb') as f:
            pickle.dump(self.optimization_results, f)
        
        # Save scalers
        with open(results_dir / 'optimized_scalers.pkl', 'wb') as f:
            pickle.dump(self.scalers, f)
        
        # Save best models separately
        for dataset_name, models in self.optimization_results.items():
            for model_name, result in models.items():
                model_filename = f"best_{model_name}_{dataset_name}.pkl"
                with open(results_dir / model_filename, 'wb') as f:
                    pickle.dump(result['best_estimator'], f)
        
        print(f"✅ Optimized models saved to {results_dir}")

def main():
    """Main hyperparameter optimization pipeline"""
    print("🚀 AI Detection Pipeline - Hyperparameter Optimization")
    print("=" * 60)
    
    optimizer = HyperparameterOptimizer()
    
    try:
        # Load data and setup
        optimizer.load_data()
        optimizer.define_parameter_grids()
        optimizer.create_base_models()
        
        # Run optimization
        optimizer.run_comprehensive_optimization()
        
        # Analyze results
        optimizer.compare_with_baseline()
        best_model = optimizer.find_best_optimized_model()
        
        # Save results
        optimizer.save_optimized_models()
        
        print("\n🎯 OPTIMIZATION SUMMARY:")
        print("✅ Hyperparameter optimization completed")
        print("✅ Best models identified and saved")
        print("✅ Performance improvements documented")
        
        print("\n🚀 NEXT STEPS:")
        print("1. Deploy the best optimized model")
        print("2. Create ensemble methods")
        print("3. Build inference pipeline")
        print("4. Implement feature selection")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during optimization: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)