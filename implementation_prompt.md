# Implementation Prompt: AI Detection Pipeline Optimization

## 🎯 Context
You have a working AI detection pipeline that processes 2,190 images in ~6 hours. The main bottlenecks are:
1. **Forensic feature extraction**: 192.6 minutes (single-threaded processing)
2. **Deep learning feature extraction**: ~180 minutes (single image inference)

Your goal is to optimize this to ~1 hour total processing time.

---

## 📋 TASK 1: Optimize Forensic Feature Extraction (PRIORITY 1)

### Your Current Code Structure:
```python
# Current problematic approach in extract_forensic_features.py
def extract_forensic_features():
    all_features = []
    for image_path in image_paths:  # ❌ Sequential processing
        image = cv2.imread(image_path)
        features = []
        
        # ❌ Expensive operations in loops
        for channel in range(3):
            channel_data = image[:,:,channel]
            features.append(np.mean(channel_data))
            features.append(np.std(channel_data))
            features.append(np.median(channel_data))  # Very expensive in loop
        
        # ❌ More expensive operations
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        fft = np.fft.fft2(gray)  # Full FFT when real FFT would work
        magnitude = np.abs(fft)
        # ... more sequential processing
        
        all_features.append(features)
    return np.array(all_features)
```

### What You Need to Implement:

#### Step 1: Create Parallel Processing Function
```python
# Create: forensic_parallel.py
from multiprocessing import Pool, cpu_count
from functools import partial
import numpy as np
import cv2
from tqdm import tqdm

def extract_forensic_single(image_path):
    """Extract forensic features from a single image - optimized version"""
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            return None
            
        # Convert to RGB and float32 for efficiency
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        
        features = []
        
        # 1. VECTORIZED color statistics (instead of channel loops)
        color_stats = np.array([
            np.mean(image, axis=(0,1)),      # RGB means
            np.std(image, axis=(0,1)),       # RGB stds  
            np.percentile(image, 50, axis=(0,1)),  # Medians (faster than np.median)
            np.percentile(image, 25, axis=(0,1)),  # 25th percentiles
            np.percentile(image, 75, axis=(0,1)),  # 75th percentiles
        ]).flatten()
        features.extend(color_stats)
        
        # 2. OPTIMIZED texture analysis
        gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        
        # Gradient analysis (vectorized)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        texture_features = [
            np.mean(np.abs(grad_x)), np.std(grad_x),
            np.mean(np.abs(grad_y)), np.std(grad_y),
            np.mean(np.sqrt(grad_x**2 + grad_y**2)),  # Gradient magnitude
        ]
        features.extend(texture_features)
        
        # 3. EFFICIENT frequency analysis (real FFT instead of complex)
        fft = np.fft.rfft2(gray)  # Real FFT - 2x faster
        magnitude = np.abs(fft)
        
        freq_features = [
            np.mean(magnitude), np.std(magnitude),
            np.sum(magnitude[:magnitude.shape[0]//4, :]),  # Low freq energy
            np.sum(magnitude[3*magnitude.shape[0]//4:, :]),  # High freq energy
        ]
        features.extend(freq_features)
        
        # 4. SIMPLIFIED noise analysis (skip expensive block processing)
        noise_kernel = np.array([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]])
        noise_response = cv2.filter2D(gray, cv2.CV_64F, noise_kernel)
        noise_features = [
            np.mean(np.abs(noise_response)),
            np.std(noise_response),
            np.percentile(np.abs(noise_response), 95),  # 95th percentile
        ]
        features.extend(noise_features)
        
        return np.array(features)
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def extract_forensic_features_parallel(image_paths, n_processes=None):
    """Extract forensic features using parallel processing"""
    if n_processes is None:
        n_processes = min(cpu_count() - 1, 8)  # Leave 1 core free, max 8
    
    print(f"Extracting forensic features using {n_processes} processes...")
    
    with Pool(n_processes) as pool:
        # Use tqdm for progress tracking
        results = list(tqdm(
            pool.imap(extract_forensic_single, image_paths),
            total=len(image_paths),
            desc="Forensic Features",
            unit="img"
        ))
    
    # Filter out failed extractions
    valid_results = [r for r in results if r is not None]
    
    if len(valid_results) != len(image_paths):
        print(f"Warning: {len(image_paths) - len(valid_results)} images failed processing")
    
    return np.array(valid_results)
```

#### Step 2: Update Your Main Script
```python
# Update extract_forensic_features.py
from forensic_parallel import extract_forensic_features_parallel

# Replace your current extraction with:
forensic_features = extract_forensic_features_parallel(image_paths)

# Expected result: 192 minutes → 25-35 minutes (6-8x speedup)
```

---

## 📋 TASK 2: Optimize Deep Learning Feature Extraction (PRIORITY 2)

### Your Current Code Issues:
```python
# Current problematic approach
def extract_deep_features():
    models = load_all_models()  # ❌ May reload repeatedly
    all_features = []
    
    for image_path in image_paths:  # ❌ Single image processing
        image = load_and_preprocess_image(image_path)
        features = []
        
        for model_name, model in models.items():
            with torch.no_grad():
                input_tensor = torch.unsqueeze(image, 0)  # ❌ Batch size = 1
                output = model(input_tensor)  # ❌ Massive GPU underutilization
                features.extend(output.flatten())
        
        all_features.append(features)
    return np.array(all_features)
```

### What You Need to Implement:

#### Step 1: Create Optimized Deep Learning Extractor
```python
# Create: deep_learning_optimized.py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
from PIL import Image
from tqdm import tqdm

class ImageDataset(Dataset):
    """Efficient dataset for batch processing"""
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, image_path

class OptimizedFeatureExtractor:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.models = {}
        self._load_models()
    
    def _load_models(self):
        """Load all models once and keep in GPU memory"""
        print(f"Loading models to {self.device}...")
        
        # EfficientNet-B4
        self.models['efficientnet'] = models.efficientnet_b4(pretrained=True)
        self.models['efficientnet'].classifier = nn.Identity()  # Remove classifier
        
        # ResNet-50
        self.models['resnet'] = models.resnet50(pretrained=True)
        self.models['resnet'].fc = nn.Identity()  # Remove classifier
        
        # DenseNet-121
        self.models['densenet'] = models.densenet121(pretrained=True)
        self.models['densenet'].classifier = nn.Identity()  # Remove classifier
        
        # MobileNet-V3
        self.models['mobilenet'] = models.mobilenet_v3_large(pretrained=True)
        self.models['mobilenet'].classifier = nn.Identity()  # Remove classifier
        
        # Move all models to device and set to eval mode
        for name, model in self.models.items():
            model = model.to(self.device)
            model.eval()
            self.models[name] = model
            print(f"✓ {name} loaded")
    
    def extract_features_batch(self, image_paths, batch_size=32):
        """Extract features using batch processing"""
        
        # Determine optimal batch size based on GPU memory
        if self.device == 'cuda':
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            if gpu_memory < 8e9:  # Less than 8GB
                batch_size = 16
            elif gpu_memory < 4e9:  # Less than 4GB
                batch_size = 8
        else:
            batch_size = 8  # Conservative for CPU
        
        print(f"Using batch size: {batch_size}")
        
        # Create dataset and dataloader
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        dataset = ImageDataset(image_paths, transform=transform)
        dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=4,  # Parallel data loading
            pin_memory=True if self.device == 'cuda' else False
        )
        
        all_features = []
        failed_paths = []
        
        with torch.no_grad():
            for batch_images, batch_paths in tqdm(dataloader, desc="Deep Features", unit="batch"):
                try:
                    batch_images = batch_images.to(self.device)
                    
                    # Extract features from all models for this batch
                    batch_features = []
                    
                    for model_name, model in self.models.items():
                        features = model(batch_images)  # Batch inference!
                        batch_features.append(features.cpu().numpy())
                    
                    # Combine features from all models
                    combined_features = np.concatenate(batch_features, axis=1)
                    all_features.append(combined_features)
                    
                except Exception as e:
                    print(f"Error processing batch: {e}")
                    failed_paths.extend(batch_paths)
        
        # Combine all batches
        if all_features:
            final_features = np.concatenate(all_features, axis=0)
        else:
            final_features = np.array([])
        
        if failed_paths:
            print(f"Warning: {len(failed_paths)} images failed processing")
        
        return final_features

def extract_deep_features_optimized(image_paths):
    """Main function to extract optimized deep features"""
    extractor = OptimizedFeatureExtractor()
    features = extractor.extract_features_batch(image_paths)
    return features
```

#### Step 2: Update Your Main Script
```python
# Update extract_deep_features.py
from deep_learning_optimized import extract_deep_features_optimized

# Replace your current extraction with:
deep_features = extract_deep_features_optimized(image_paths)

# Expected result: 180 minutes → 20-30 minutes (6-9x speedup)
```

---

## 📋 TASK 3: Add Progress Tracking (PRIORITY 3)

### Create Progress Tracking Utility
```python
# Create: progress_tracker.py
import time
import psutil
from tqdm import tqdm
import numpy as np

class PerformanceTracker:
    def __init__(self, total_items, description="Processing"):
        self.total_items = total_items
        self.description = description
        self.start_time = time.time()
        self.processed_items = 0
        
        # Initialize tqdm progress bar
        self.pbar = tqdm(
            total=total_items,
            desc=description,
            unit="img",
            unit_scale=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'
        )
    
    def update(self, n=1):
        """Update progress"""
        self.processed_items += n
        self.pbar.update(n)
        
        # Update postfix with current stats
        elapsed = time.time() - self.start_time
        if elapsed > 0:
            rate = self.processed_items / elapsed
            memory_usage = psutil.Process().memory_info().rss / 1024 / 1024  # MB
            
            self.pbar.set_postfix({
                'Rate': f'{rate:.1f}img/s',
                'Mem': f'{memory_usage:.0f}MB'
            })
    
    def close(self):
        """Close progress bar and show final stats"""
        elapsed = time.time() - self.start_time
        rate = self.processed_items / elapsed if elapsed > 0 else 0
        
        self.pbar.close()
        print(f"\n✓ Completed {self.processed_items} items in {elapsed:.1f}s ({rate:.1f} items/s)")

# Usage in your extraction functions:
def extract_with_progress(image_paths, extraction_function):
    tracker = PerformanceTracker(len(image_paths), "Feature Extraction")
    
    results = []
    for image_path in image_paths:
        result = extraction_function(image_path)
        results.append(result)
        tracker.update(1)
    
    tracker.close()
    return results
```

---

## 📋 Testing Your Optimizations

### Step 1: Test on Small Subset First
```python
# Create: test_optimizations.py
import time
import numpy as np

def benchmark_extraction(image_paths