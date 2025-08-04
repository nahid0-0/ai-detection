#!/usr/bin/env python3
"""
Ensemble Model Creation for AI Detection Pipeline
Combines multiple models to achieve superior performance
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
import xgboost as xgb
from pathlib import Path
import time
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class EnsembleModelBuilder:
    def __init__(self):
        self.ensemble_models = {}
        self.individual_models = {}
        self.scalers = {}
        self.results = {}
        
    def load_data(self):
        """Load the ultimate feature dataset for ensemble training"""
        print("📥 Loading ultimate feature dataset...")
        
        base_path = Path(__file__).parent
        ultimate_data = np.load(base_path / 'features/fusion/ultimate_features.npz', allow_pickle=True)
        
        self.features = ultimate_data['features']
        self.labels = ultimate_data['labels']
        self.feature_names = ultimate_data['feature_names']
        
        print(f"✅ Loaded dataset: {self.features.shape[0]} samples, {self.features.shape[1]} features")
    
    def prepare_data(self):
        """Prepare train/test splits and scaling"""
        print("\n🔧 Preparing data for ensemble training...")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.features, self.labels, test_size=0.2, random_state=42, stratify=self.labels
        )
        
        # Scale features
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"✅ Train set: {self.X_train_scaled.shape[0]} samples")
        print(f"✅ Test set: {self.X_test_scaled.shape[0]} samples")
    
    def create_base_models(self):
        """Create optimized base models for ensemble"""
        print("\n🤖 Creating optimized base models...")
        
        # Use best parameters from baseline results
        self.base_models = {
            'svm_rbf': SVC(
                C=10,
                gamma='scale',
                kernel='rbf',
                random_state=42,
                class_weight='balanced',
                probability=True
            ),
            'svm_poly': SVC(
                C=1,
                gamma='scale',
                kernel='poly',
                degree=3,
                random_state=42,
                class_weight='balanced',
                probability=True
            ),
            'xgboost': xgb.XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                eval_metric='logloss',
                n_jobs=-1,
                verbosity=0
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=300,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'logistic': LogisticRegression(
                C=1,
                penalty='l2',
                solver='liblinear',
                random_state=42,
                class_weight='balanced',
                max_iter=1000
            )
        }
        
        print(f"✅ Created {len(self.base_models)} base models")
    
    def train_individual_models(self):
        """Train individual models and evaluate their performance"""
        print("\n🎯 Training individual models...")
        
        individual_results = {}
        
        for name, model in tqdm(self.base_models.items(), desc="Training base models"):
            start_time = time.time()
            
            # Train model
            model.fit(self.X_train_scaled, self.y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test_scaled)
            y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, self.X_train_scaled, self.y_train,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring='accuracy'
            )
            
            training_time = time.time() - start_time
            
            individual_results[name] = {
                'model': model,
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'training_time': training_time,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"  {name}: Acc={accuracy:.3f}, AUC={roc_auc:.3f}, CV={cv_scores.mean():.3f}±{cv_scores.std():.3f}")
        
        self.individual_results = individual_results
        return individual_results
    
    def create_voting_ensemble(self):
        """Create voting ensemble (both hard and soft voting)"""
        print("\n🗳️  Creating voting ensembles...")
        
        # Select top performing models for ensemble
        estimators = [
            ('svm_rbf', self.base_models['svm_rbf']),
            ('xgboost', self.base_models['xgboost']),
            ('random_forest', self.base_models['random_forest'])
        ]
        
        # Hard voting ensemble
        hard_voting = VotingClassifier(
            estimators=estimators,
            voting='hard',
            n_jobs=-1
        )
        
        # Soft voting ensemble
        soft_voting = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=-1
        )
        
        self.ensemble_models['hard_voting'] = hard_voting
        self.ensemble_models['soft_voting'] = soft_voting
        
        print("✅ Created hard and soft voting ensembles")
    
    def create_stacking_ensemble(self):
        """Create stacking ensemble with meta-learner"""
        print("\n📚 Creating stacking ensemble...")
        
        # Base estimators for stacking
        base_estimators = [
            ('svm_rbf', self.base_models['svm_rbf']),
            ('xgboost', self.base_models['xgboost']),
            ('random_forest', self.base_models['random_forest'])
        ]
        
        # Meta-learner (final estimator)
        meta_learner = LogisticRegression(
            random_state=42,
            class_weight='balanced'
        )
        
        # Stacking classifier
        stacking_ensemble = StackingClassifier(
            estimators=base_estimators,
            final_estimator=meta_learner,
            cv=5,
            n_jobs=-1
        )
        
        self.ensemble_models['stacking'] = stacking_ensemble
        
        print("✅ Created stacking ensemble with logistic regression meta-learner")
    
    def create_weighted_ensemble(self):
        """Create custom weighted ensemble based on individual performance"""
        print("\n⚖️  Creating weighted ensemble...")
        
        # Calculate weights based on individual model performance
        weights = {}
        total_score = 0
        
        for name, result in self.individual_results.items():
            if name in ['svm_rbf', 'xgboost', 'random_forest']:  # Top performers
                score = result['roc_auc']
                weights[name] = score
                total_score += score
        
        # Normalize weights
        for name in weights:
            weights[name] = weights[name] / total_score
        
        print("📊 Model weights:")
        for name, weight in weights.items():
            print(f"  {name}: {weight:.3f}")
        
        self.ensemble_weights = weights
        
        print("✅ Created weighted ensemble")
    
    def train_ensembles(self):
        """Train all ensemble models"""
        print("\n🚀 Training ensemble models...")
        
        ensemble_results = {}
        
        for name, ensemble in tqdm(self.ensemble_models.items(), desc="Training ensembles"):
            start_time = time.time()
            
            # Train ensemble
            ensemble.fit(self.X_train_scaled, self.y_train)
            
            # Make predictions
            y_pred = ensemble.predict(self.X_test_scaled)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            
            # Only calculate ROC-AUC if predict_proba is available
            if hasattr(ensemble, 'predict_proba'):
                y_pred_proba = ensemble.predict_proba(self.X_test_scaled)[:, 1]
                roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            else:
                y_pred_proba = None
                roc_auc = None
            
            # Cross-validation
            cv_scores = cross_val_score(
                ensemble, self.X_train_scaled, self.y_train,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring='accuracy'
            )
            
            training_time = time.time() - start_time
            
            ensemble_results[name] = {
                'model': ensemble,
                'accuracy': accuracy,
                'roc_auc': roc_auc if roc_auc is not None else 0.0,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'training_time': training_time,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            auc_str = f"{roc_auc:.3f}" if roc_auc is not None else "N/A"
            print(f"  {name}: Acc={accuracy:.3f}, AUC={auc_str}, Time={training_time:.1f}s")
        
        self.ensemble_results = ensemble_results
        return ensemble_results
    
    def evaluate_weighted_ensemble(self):
        """Evaluate custom weighted ensemble"""
        print("\n⚖️  Evaluating weighted ensemble...")
        
        # Get predictions from top models
        svm_proba = self.individual_results['svm_rbf']['probabilities']
        xgb_proba = self.individual_results['xgboost']['probabilities']
        rf_proba = self.individual_results['random_forest']['probabilities']
        
        # Calculate weighted average
        weighted_proba = (
            self.ensemble_weights['svm_rbf'] * svm_proba +
            self.ensemble_weights['xgboost'] * xgb_proba +
            self.ensemble_weights['random_forest'] * rf_proba
        )
        
        # Convert to predictions
        weighted_pred = (weighted_proba > 0.5).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(self.y_test, weighted_pred)
        roc_auc = roc_auc_score(self.y_test, weighted_proba)
        
        self.weighted_ensemble_result = {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'predictions': weighted_pred,
            'probabilities': weighted_proba
        }
        
        print(f"  Weighted Ensemble: Acc={accuracy:.3f}, AUC={roc_auc:.3f}")
        
        return self.weighted_ensemble_result
    
    def compare_all_models(self):
        """Compare all models including individuals and ensembles"""
        print("\n📊 COMPREHENSIVE MODEL COMPARISON")
        print("=" * 80)
        
        comparison_data = []
        
        # Add individual models
        for name, result in self.individual_results.items():
            comparison_data.append({
                'Model': f"Individual_{name}",
                'Type': 'Individual',
                'Accuracy': f"{result['accuracy']:.4f}",
                'ROC-AUC': f"{result['roc_auc']:.4f}",
                'CV Mean': f"{result['cv_mean']:.4f}",
                'CV Std': f"{result['cv_std']:.4f}",
                'Time (s)': f"{result['training_time']:.1f}"
            })
        
        # Add ensemble models
        for name, result in self.ensemble_results.items():
            comparison_data.append({
                'Model': f"Ensemble_{name}",
                'Type': 'Ensemble',
                'Accuracy': f"{result['accuracy']:.4f}",
                'ROC-AUC': f"{result['roc_auc']:.4f}" if result['roc_auc'] > 0 else "N/A",
                'CV Mean': f"{result['cv_mean']:.4f}",
                'CV Std': f"{result['cv_std']:.4f}",
                'Time (s)': f"{result['training_time']:.1f}"
            })
        
        # Add weighted ensemble
        weighted_result = self.weighted_ensemble_result
        comparison_data.append({
            'Model': 'Ensemble_weighted',
            'Type': 'Ensemble',
            'Accuracy': f"{weighted_result['accuracy']:.4f}",
            'ROC-AUC': f"{weighted_result['roc_auc']:.4f}",
            'CV Mean': 'N/A',
            'CV Std': 'N/A',
            'Time (s)': '0.0'
        })
        
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        return comparison_df
    
    def find_champion_model(self):
        """Identify the best performing model overall"""
        print("\n🏆 CHAMPION MODEL IDENTIFICATION")
        print("=" * 50)
        
        all_models = {}
        
        # Add individual models
        for name, result in self.individual_results.items():
            all_models[f"individual_{name}"] = result
        
        # Add ensemble models
        for name, result in self.ensemble_results.items():
            all_models[f"ensemble_{name}"] = result
        
        # Add weighted ensemble
        all_models['ensemble_weighted'] = self.weighted_ensemble_result
        
        # Find best by accuracy and ROC-AUC
        best_accuracy = max(all_models.items(), key=lambda x: x[1]['accuracy'])
        best_roc_auc = max(all_models.items(), key=lambda x: x[1]['roc_auc'])
        
        print(f"🥇 Best Accuracy: {best_accuracy[0]}")
        print(f"   Accuracy: {best_accuracy[1]['accuracy']:.4f}")
        print(f"   ROC-AUC: {best_accuracy[1]['roc_auc']:.4f}")
        
        print(f"\n🎯 Best ROC-AUC: {best_roc_auc[0]}")
        print(f"   Accuracy: {best_roc_auc[1]['accuracy']:.4f}")
        print(f"   ROC-AUC: {best_roc_auc[1]['roc_auc']:.4f}")
        
        return best_accuracy, best_roc_auc
    
    def save_ensemble_models(self):
        """Save all trained models"""
        print("\n💾 Saving ensemble models...")
        
        base_path = Path(__file__).parent
        results_dir = base_path / 'results/ensemble_models'
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save individual models
        for name, result in self.individual_results.items():
            with open(results_dir / f"individual_{name}.pkl", 'wb') as f:
                pickle.dump(result['model'], f)
        
        # Save ensemble models
        for name, result in self.ensemble_results.items():
            with open(results_dir / f"ensemble_{name}.pkl", 'wb') as f:
                pickle.dump(result['model'], f)
        
        # Save scaler
        with open(results_dir / 'ensemble_scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save results
        with open(results_dir / 'ensemble_results.pkl', 'wb') as f:
            pickle.dump({
                'individual': self.individual_results,
                'ensemble': self.ensemble_results,
                'weighted': self.weighted_ensemble_result
            }, f)
        
        print(f"✅ All models saved to {results_dir}")

def main():
    """Main ensemble model building pipeline"""
    print("🚀 AI Detection Pipeline - Ensemble Model Creation")
    print("=" * 60)
    
    builder = EnsembleModelBuilder()
    
    try:
        # Load and prepare data
        builder.load_data()
        builder.prepare_data()
        builder.create_base_models()
        
        # Train individual models
        builder.train_individual_models()
        
        # Create and train ensembles
        builder.create_voting_ensemble()
        builder.create_stacking_ensemble()
        builder.create_weighted_ensemble()
        builder.train_ensembles()
        builder.evaluate_weighted_ensemble()
        
        # Compare and analyze
        builder.compare_all_models()
        best_acc, best_auc = builder.find_champion_model()
        
        # Save models
        builder.save_ensemble_models()
        
        print("\n🎯 ENSEMBLE SUMMARY:")
        print("✅ Individual and ensemble models trained")
        print("✅ Comprehensive performance comparison completed")
        print("✅ Champion models identified")
        print("✅ All models saved for deployment")
        
        print("\n🚀 NEXT STEPS:")
        print("1. Deploy the champion model")
        print("2. Create inference pipeline")
        print("3. Build user interface")
        print("4. Implement feature selection")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during ensemble creation: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)