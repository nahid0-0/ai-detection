#!/usr/bin/env python3
"""
Deep Learning Feature Extraction for AI Detection

This script extracts deep learning features using pre-trained CNN models
specifically optimized for AI-generated image detection.
"""

import sys
import time
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def extract_deep_features(img_path: Path, models: Dict) -> np.ndarray:
    """Extract deep learning features from a single image using multiple CNN models."""
    from PIL import Image
    import torch
    import torchvision.transforms as transforms
    import numpy as np
    
    # Load and preprocess image
    try:
        with Image.open(img_path) as img:
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Define transforms for different models
            transform_224 = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            transform_299 = transforms.Compose([
                transforms.Resize((299, 299)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            all_features = []
            
            # Extract features from each model
            for model_name, model_info in models.items():
                model = model_info['model']
                input_size = model_info['input_size']
                
                # Choose appropriate transform
                if input_size == 299:
                    img_tensor = transform_299(img).unsqueeze(0)
                else:
                    img_tensor = transform_224(img).unsqueeze(0)
                
                # Move to device
                device = next(model.parameters()).device
                img_tensor = img_tensor.to(device)
                
                # Extract features
                with torch.no_grad():
                    features = model(img_tensor)
                    
                    # Handle different output formats
                    if isinstance(features, torch.Tensor):
                        if len(features.shape) > 2:
                            # Global average pooling if needed
                            features = torch.mean(features, dim=[2, 3]) if len(features.shape) == 4 else features
                        features = features.squeeze().cpu().numpy()
                    else:
                        # Handle tuple outputs (some models return multiple outputs)
                        features = features[0].squeeze().cpu().numpy()
                    
                    # Ensure 1D array
                    if len(features.shape) > 1:
                        features = features.flatten()
                    
                    all_features.append(features)
            
            # Concatenate all features
            combined_features = np.concatenate(all_features)
            return combined_features.astype(np.float32)
            
    except Exception as e:
        logger.error(f"Error extracting features from {img_path}: {e}")
        # Return zeros if extraction fails
        total_features = sum(models[name]['feature_dim'] for name in models)
        return np.zeros(total_features, dtype=np.float32)

def load_models():
    """Load pre-trained CNN models for feature extraction."""
    import torch
    import torchvision.models as models
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Using device: {device}")
    
    model_dict = {}
    
    try:
        # 1. EfficientNet-B4 (excellent for image analysis)
        print("📥 Loading EfficientNet-B4...")
        efficientnet = models.efficientnet_b4(pretrained=True)
        efficientnet.classifier = torch.nn.Identity()  # Remove final classification layer
        efficientnet.eval()
        efficientnet.to(device)
        
        model_dict['efficientnet_b4'] = {
            'model': efficientnet,
            'input_size': 224,
            'feature_dim': 1792
        }
        
    except Exception as e:
        print(f"⚠️  Could not load EfficientNet-B4: {e}")
    
    try:
        # 2. ResNet-50 (robust feature extractor)
        print("📥 Loading ResNet-50...")
        resnet = models.resnet50(pretrained=True)
        resnet.fc = torch.nn.Identity()  # Remove final layer
        resnet.eval()
        resnet.to(device)
        
        model_dict['resnet50'] = {
            'model': resnet,
            'input_size': 224,
            'feature_dim': 2048
        }
        
    except Exception as e:
        print(f"⚠️  Could not load ResNet-50: {e}")
    
    try:
        # 3. DenseNet-121 (dense connections, good for fine details)
        print("📥 Loading DenseNet-121...")
        densenet = models.densenet121(pretrained=True)
        densenet.classifier = torch.nn.Identity()
        densenet.eval()
        densenet.to(device)
        
        model_dict['densenet121'] = {
            'model': densenet,
            'input_size': 224,
            'feature_dim': 1024
        }
        
    except Exception as e:
        print(f"⚠️  Could not load DenseNet-121: {e}")
    
    try:
        # 4. MobileNet-V3 (efficient, good for texture analysis)
        print("📥 Loading MobileNet-V3...")
        mobilenet = models.mobilenet_v3_large(pretrained=True)
        mobilenet.classifier = torch.nn.Identity()
        mobilenet.eval()
        mobilenet.to(device)
        
        model_dict['mobilenet_v3'] = {
            'model': mobilenet,
            'input_size': 224,
            'feature_dim': 960
        }
        
    except Exception as e:
        print(f"⚠️  Could not load MobileNet-V3: {e}")
    
    if not model_dict:
        # Fallback: try to load at least one basic model
        print("🔄 Attempting fallback to basic ResNet...")
        try:
            resnet = models.resnet18(pretrained=True)
            resnet.fc = torch.nn.Identity()
            resnet.eval()
            resnet.to(device)
            
            model_dict['resnet18'] = {
                'model': resnet,
                'input_size': 224,
                'feature_dim': 512
            }
        except Exception as e:
            print(f"❌ Could not load any models: {e}")
            return None
    
    total_features = sum(model_dict[name]['feature_dim'] for name in model_dict)
    print(f"✅ Loaded {len(model_dict)} models with {total_features} total features")
    
    return model_dict

def get_deep_feature_names(models: Dict) -> List[str]:
    """Generate feature names for all deep learning features."""
    names = []
    
    for model_name, model_info in models.items():
        feature_dim = model_info['feature_dim']
        for i in range(feature_dim):
            names.append(f'{model_name}_feature_{i:04d}')
    
    return names

def main():
    """Extract deep learning features from all processed images."""
    print("🧠 Starting Deep Learning Feature Extraction")
    print("=" * 55)
    
    start_time = time.time()
    
    # Check for PyTorch
    try:
        import torch
        import torchvision
        print(f"🔧 PyTorch version: {torch.__version__}")
        print(f"🔧 Torchvision version: {torchvision.__version__}")
        print(f"🔧 CUDA available: {torch.cuda.is_available()}")
    except ImportError:
        print("❌ PyTorch not found. Please install with:")
        print("   pip install torch torchvision")
        return 1
    
    # Load existing features to get image paths
    existing_features_path = Path("data/features/extracted_features.npz")
    if not existing_features_path.exists():
        print("❌ No existing features found. Run the main pipeline first.")
        return 1
    
    # Load existing data
    existing_data = np.load(existing_features_path)
    existing_paths = existing_data['paths']
    existing_labels = existing_data['labels']
    
    print(f"📸 Processing {len(existing_paths)} images for deep learning features...")
    
    # Load models
    models = load_models()
    if models is None:
        print("❌ Could not load any models. Exiting.")
        return 1
    
    # Calculate total feature dimensions
    total_feature_dim = sum(models[name]['feature_dim'] for name in models)
    print(f"🎯 Total deep features per image: {total_feature_dim}")
    
    # Extract deep learning features
    all_deep_features = []
    processed_count = 0
    failed_count = 0
    total_images = len(existing_paths)
    
    print(f"🔄 Starting feature extraction...")
    
    for i, img_path_str in enumerate(existing_paths):
        try:
            img_path = Path(img_path_str)
            if img_path.exists():
                deep_features = extract_deep_features(img_path, models)
                all_deep_features.append(deep_features)
                processed_count += 1
            else:
                # Add zeros for missing image
                all_deep_features.append(np.zeros(total_feature_dim, dtype=np.float32))
                failed_count += 1
                
        except Exception as e:
            logger.error(f"Failed to process {img_path_str}: {e}")
            all_deep_features.append(np.zeros(total_feature_dim, dtype=np.float32))
            failed_count += 1
        
        # Progress reporting (every 25 images or at completion)
        current_progress = i + 1
        if current_progress % 25 == 0 or current_progress == total_images:
            percentage = (current_progress / total_images) * 100
            elapsed_time = time.time() - start_time
            rate = current_progress / elapsed_time if elapsed_time > 0 else 0
            remaining = total_images - current_progress
            eta_seconds = remaining / rate if rate > 0 else 0
            eta_minutes = eta_seconds / 60
            
            # Create progress bar
            bar_length = 30
            filled_length = int(bar_length * current_progress // total_images)
            bar = '█' * filled_length + '░' * (bar_length - filled_length)
            
            print(f"   📊 [{bar}] {percentage:.1f}% ({current_progress}/{total_images}) | "
                  f"✅ {processed_count} | ❌ {failed_count} | "
                  f"⚡ {rate:.2f} img/s | ⏱️  ETA: {eta_minutes:.1f}m")
    
    # Convert to numpy array
    deep_features_array = np.array(all_deep_features)
    
    print(f"\n✅ Deep learning feature extraction completed:")
    print(f"   Processed: {processed_count}/{len(existing_paths)} images")
    print(f"   Failed: {failed_count}")
    print(f"   Feature dimensions: {deep_features_array.shape}")
    
    # Create features directory structure
    deep_features_dir = Path("features/deep_learning")
    deep_features_dir.mkdir(parents=True, exist_ok=True)
    
    # Save deep learning features
    deep_features_path = deep_features_dir / "deep_features.npz"
    np.savez_compressed(
        deep_features_path,
        features=deep_features_array,
        labels=existing_labels,
        paths=existing_paths,
        feature_names=get_deep_feature_names(models),
        model_info={name: {'feature_dim': info['feature_dim'], 'input_size': info['input_size']} 
                   for name, info in models.items()}
    )
    
    print(f"💾 Deep learning features saved to: {deep_features_path}")
    
    # Load existing forensic features for ultimate fusion
    try:
        forensic_data = np.load("features/forensic/forensic_features.npz")
        forensic_features = forensic_data['features']
        forensic_feature_names = forensic_data['feature_names']
        
        # Load basic features
        basic_features = existing_data['features']
        basic_feature_names = existing_data['feature_names']
        
        # Create ultimate combined features (basic + forensic + deep)
        ultimate_features = np.hstack([basic_features, forensic_features, deep_features_array])
        ultimate_feature_names = (list(basic_feature_names) + 
                                list(forensic_feature_names) + 
                                get_deep_feature_names(models))
        
        # Save ultimate combined features
        ultimate_features_path = Path("features/fusion/ultimate_features.npz")
        ultimate_features_path.parent.mkdir(parents=True, exist_ok=True)
        
        np.savez_compressed(
            ultimate_features_path,
            features=ultimate_features,
            labels=existing_labels,
            paths=existing_paths,
            feature_names=ultimate_feature_names
        )
        
        print(f"💾 Ultimate combined features saved to: {ultimate_features_path}")
        print(f"   Total features: {ultimate_features.shape[1]} "
              f"({len(basic_feature_names)} basic + {len(forensic_feature_names)} forensic + "
              f"{len(get_deep_feature_names(models))} deep)")
        
    except Exception as e:
        print(f"⚠️  Could not create ultimate combined features: {e}")
        print("   Deep features saved separately. You can combine them manually later.")
    
    # Summary
    total_time = time.time() - start_time
    print(f"\n✨ Deep learning feature extraction completed!")
    print(f"⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"📊 Feature breakdown:")
    print(f"   Models used: {list(models.keys())}")
    print(f"   Deep features: {total_feature_dim}")
    if 'ultimate_features' in locals():
        print(f"   Ultimate dataset: {ultimate_features.shape[1]} total features")
    
    # Cleanup GPU memory
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("🧹 GPU memory cleared")
    except:
        pass
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)