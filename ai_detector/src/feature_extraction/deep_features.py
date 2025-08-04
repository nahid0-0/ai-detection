import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
import pickle
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DeepFeatureExtractor:
    """Extract deep learning features from images using pretrained CNNs."""
    
    def __init__(self, model_name: str = 'efficientnet_b4', 
                 feature_layers: List[str] = None,
                 device: str = 'auto'):
        """
        Initialize feature extractor.
        
        Args:
            model_name: Name of pretrained model
            feature_layers: List of layer names to extract features from
            device: Device to use ('auto', 'cuda', 'cpu')
        """
        self.model_name = model_name
        self.device = self._get_device(device)
        
        # Default feature layers for different models
        if feature_layers is None:
            if 'efficientnet' in model_name:
                self.feature_layers = ['features.5', 'features.7', 'classifier']
            elif 'resnet' in model_name:
                self.feature_layers = ['layer3', 'layer4', 'avgpool']
            else:
                self.feature_layers = ['classifier']
        else:
            self.feature_layers = feature_layers
        
        # Initialize model
        self.model = self._load_model()
        self.model.eval()
        self.model.to(self.device)
        
        # Setup transforms
        self.transform = self._get_transforms()
        
        # Feature storage
        self.features = {}
        self._register_hooks()
        
    def _get_device(self, device: str) -> torch.device:
        """Get the appropriate device."""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(device)
    
    def _load_model(self) -> nn.Module:
        """Load pretrained model."""
        logger.info(f"Loading {self.model_name} model...")
        
        if self.model_name == 'efficientnet_b4':
            model = models.efficientnet_b4(pretrained=True)
        elif self.model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=True)
        elif self.model_name == 'resnet50':
            model = models.resnet50(pretrained=True)
        elif self.model_name == 'resnet101':
            model = models.resnet101(pretrained=True)
        elif self.model_name == 'densenet121':
            model = models.densenet121(pretrained=True)
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")
        
        # Remove classification head for feature extraction
        if hasattr(model, 'classifier'):
            model.classifier = nn.Identity()
        elif hasattr(model, 'fc'):
            model.fc = nn.Identity()
        
        return model
    
    def _get_transforms(self) -> transforms.Compose:
        """Get image transforms for the model."""
        if 'efficientnet' in self.model_name:
            return transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        elif 'resnet' in self.model_name:
            return transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            return transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
    
    def _register_hooks(self):
        """Register hooks to extract features from intermediate layers."""
        def get_activation(name):
            def hook(model, input, output):
                if isinstance(output, torch.Tensor):
                    # Global average pooling for spatial features
                    if len(output.shape) > 2:
                        output = torch.nn.functional.adaptive_avg_pool2d(output, (1, 1))
                    self.features[name] = output.flatten().detach().cpu()
            return hook
        
        # Register hooks for specified layers
        for name, module in self.model.named_modules():
            if name in self.feature_layers:
                module.register_forward_hook(get_activation(name))
    
    def extract_features(self, image_path: Path) -> Dict[str, np.ndarray]:
        """Extract features from a single image."""
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Clear previous features
            self.features = {}
            
            # Forward pass
            with torch.no_grad():
                _ = self.model(image_tensor)
            
            # Convert features to numpy arrays
            features_dict = {}
            for layer_name, feature_tensor in self.features.items():
                features_dict[layer_name] = feature_tensor.numpy()
            
            return features_dict
            
        except Exception as e:
            logger.error(f"Error extracting features from {image_path}: {e}")
            return {}
    
    def extract_dataset_features(self, dataset_path: str, 
                                output_path: str,
                                batch_size: int = 32) -> Dict:
        """Extract features from entire dataset."""
        dataset_path = Path(dataset_path)
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Collect all image paths
        image_paths = []
        labels = []
        
        for split in ['train', 'val', 'test']:
            split_path = dataset_path / split
            if not split_path.exists():
                continue
            
            for category in ['real_images', 'ai_images']:
                category_path = split_path / category
                if category_path.exists():
                    files = list(category_path.glob('*.jpg')) + list(category_path.glob('*.png'))
                    files = [f for f in files if not f.name.startswith('.')]
                    
                    for file_path in files:
                        image_paths.append(file_path)
                        labels.append(0 if category == 'real_images' else 1)
        
        logger.info(f"Found {len(image_paths)} images to process")
        
        # Extract features
        all_features = []
        all_labels = []
        all_paths = []
        
        for i, (image_path, label) in enumerate(tqdm(zip(image_paths, labels), 
                                                   total=len(image_paths),
                                                   desc="Extracting features")):
            features = self.extract_features(image_path)
            
            if features:
                # Concatenate features from all layers
                combined_features = np.concatenate(list(features.values()))
                
                all_features.append(combined_features)
                all_labels.append(label)
                all_paths.append(str(image_path))
            
            # Save progress periodically
            if (i + 1) % 100 == 0:
                self._save_progress(all_features, all_labels, all_paths, output_path)
        
        # Final save
        self._save_progress(all_features, all_labels, all_paths, output_path)
        
        # Create feature matrix
        feature_matrix = np.array(all_features)
        labels_array = np.array(all_labels)
        
        # Save results
        results = {
            'features': feature_matrix,
            'labels': labels_array,
            'paths': all_paths,
            'model_name': self.model_name,
            'feature_layers': self.feature_layers,
            'feature_dim': feature_matrix.shape[1]
        }
        
        # Save as pickle
        with open(output_path / 'deep_features.pkl', 'wb') as f:
            pickle.dump(results, f)
        
        # Save as CSV for easy access
        df = pd.DataFrame(feature_matrix)
        df['label'] = labels_array
        df['path'] = all_paths
        df.to_csv(output_path / 'deep_features.csv', index=False)
        
        logger.info(f"Features extracted: {feature_matrix.shape}")
        logger.info(f"Features saved to: {output_path}")
        
        return results
    
    def _save_progress(self, features: List, labels: List, paths: List, output_path: Path):
        """Save progress during feature extraction."""
        if features:
            temp_results = {
                'features': np.array(features),
                'labels': np.array(labels),
                'paths': paths
            }
            with open(output_path / 'temp_features.pkl', 'wb') as f:
                pickle.dump(temp_results, f)

def main():
    """Main function to extract deep features."""
    # Configuration
    config = {
        'model_name': 'efficientnet_b4',
        'feature_layers': ['features.5', 'features.7', 'classifier'],
        'device': 'auto'
    }
    
    # Paths
    dataset_path = "data/datasets"
    output_path = "features/deep_learning"
    
    # Create output directory
    os.makedirs(output_path, exist_ok=True)
    
    # Initialize feature extractor
    extractor = DeepFeatureExtractor(**config)
    
    # Extract features
    logger.info("Starting deep feature extraction...")
    results = extractor.extract_dataset_features(dataset_path, output_path)
    
    # Print summary
    print(f"\n=== DEEP FEATURE EXTRACTION SUMMARY ===")
    print(f"Model: {config['model_name']}")
    print(f"Feature layers: {config['feature_layers']}")
    print(f"Feature dimension: {results['feature_dim']}")
    print(f"Total samples: {len(results['labels'])}")
    print(f"Real images: {np.sum(results['labels'] == 0)}")
    print(f"AI images: {np.sum(results['labels'] == 1)}")
    print(f"Features saved to: {output_path}")

if __name__ == "__main__":
    main() 