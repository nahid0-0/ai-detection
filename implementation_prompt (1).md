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
from forensic_parallel import extract_forensic_features_parallel
from deep_learning_optimized import extract_deep_features_optimized

def benchmark_extraction(image_paths, extraction_function, name):
    """Benchmark an extraction function"""
    print(f"\n🧪 Testing {name}...")
    print(f"Dataset size: {len(image_paths)} images")
    
    start_time = time.time()
    features = extraction_function(image_paths)
    end_time = time.time()
    
    elapsed = end_time - start_time
    rate = len(image_paths) / elapsed if elapsed > 0 else 0
    
    print(f"✅ {name} Results:")
    print(f"   Time: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    print(f"   Rate: {rate:.2f} images/second")
    print(f"   Features shape: {features.shape}")
    print(f"   Memory usage: {features.nbytes / 1024 / 1024:.1f} MB")
    
    return features, elapsed, rate

def test_optimizations():
    """Test optimizations on a small subset"""
    
    # Load a small subset for testing (100 images)
    import glob
    all_images = glob.glob("data/processed/*.jpg")[:100]  # First 100 images
    
    print(f"🔬 OPTIMIZATION TESTING")
    print(f"Testing on {len(all_images)} images...")
    
    # Test forensic features
    forensic_features, forensic_time, forensic_rate = benchmark_extraction(
        all_images, 
        extract_forensic_features_parallel, 
        "Parallel Forensic Extraction"
    )
    
    # Test deep learning features  
    deep_features, deep_time, deep_rate = benchmark_extraction(
        all_images,
        extract_deep_features_optimized,
        "Batch Deep Learning Extraction"
    )
    
    # Calculate projected performance for full dataset
    full_dataset_size = 2190
    projected_forensic = (forensic_time / len(all_images)) * full_dataset_size / 60  # minutes
    projected_deep = (deep_time / len(all_images)) * full_dataset_size / 60  # minutes
    projected_total = projected_forensic + projected_deep
    
    print(f"\n📊 PROJECTED FULL DATASET PERFORMANCE:")
    print(f"   Forensic: {projected_forensic:.1f} minutes (vs 192.6 min baseline)")
    print(f"   Deep Learning: {projected_deep:.1f} minutes (vs 180 min baseline)")
    print(f"   Total: {projected_total:.1f} minutes (vs 375 min baseline)")
    print(f"   Speedup: {375/projected_total:.1f}x faster")
    
    return forensic_features, deep_features

if __name__ == "__main__":
    test_optimizations()
```

### Step 2: Validate Feature Quality
```python
# Create: validate_features.py
import numpy as np
from scipy.stats import pearsonr

def validate_feature_consistency(old_features, new_features, tolerance=1e-6):
    """Validate that optimized features match original features"""
    
    print("🔍 FEATURE VALIDATION")
    
    # Check shapes
    if old_features.shape != new_features.shape:
        print(f"❌ Shape mismatch: {old_features.shape} vs {new_features.shape}")
        return False
    
    # Check for NaN or infinite values
    old_invalid = np.isnan(old_features).sum() + np.isinf(old_features).sum()
    new_invalid = np.isnan(new_features).sum() + np.isinf(new_features).sum()
    
    print(f"Invalid values - Old: {old_invalid}, New: {new_invalid}")
    
    # Check correlation between old and new features
    correlations = []
    for i in range(old_features.shape[1]):
        if np.std(old_features[:, i]) > 0 and np.std(new_features[:, i]) > 0:
            corr, _ = pearsonr(old_features[:, i], new_features[:, i])
            correlations.append(corr)
    
    mean_correlation = np.mean(correlations)
    min_correlation = np.min(correlations)
    
    print(f"Feature correlations - Mean: {mean_correlation:.4f}, Min: {min_correlation:.4f}")
    
    # Check statistical properties
    old_mean = np.mean(old_features, axis=0)
    new_mean = np.mean(new_features, axis=0)
    mean_diff = np.mean(np.abs(old_mean - new_mean))
    
    old_std = np.std(old_features, axis=0)
    new_std = np.std(new_features, axis=0)
    std_diff = np.mean(np.abs(old_std - new_std))
    
    print(f"Statistical differences - Mean: {mean_diff:.6f}, Std: {std_diff:.6f}")
    
    # Overall validation
    if mean_correlation > 0.99 and mean_diff < tolerance and std_diff < tolerance:
        print("✅ Feature validation PASSED")
        return True
    else:
        print("❌ Feature validation FAILED")
        return False

# Usage:
# old_features = np.load("features/old_forensic_features.npz")['features']
# new_features = extract_forensic_features_parallel(image_paths)
# validate_feature_consistency(old_features, new_features)
```

---

## 📋 TASK 4: Create Complete Optimized Pipeline

### Create Master Script
```python
# Create: run_optimized_pipeline.py
import os
import time
import numpy as np
import glob
from pathlib import Path

from forensic_parallel import extract_forensic_features_parallel
from deep_learning_optimized import extract_deep_features_optimized
from progress_tracker import PerformanceTracker
from validate_features import validate_feature_consistency

def create_feature_directories():
    """Create necessary directories"""
    dirs = [
        "features/optimized",
        "features/benchmarks", 
        "data/reports"
    ]
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)

def load_image_paths_and_labels():
    """Load image paths and labels"""
    # Load from your existing splits
    train_data = np.load("data/splits/train_split.npz", allow_pickle=True)
    val_data = np.load("data/splits/val_split.npz", allow_pickle=True)
    test_data = np.load("data/splits/test_split.npz", allow_pickle=True)
    
    # Combine all data
    all_paths = np.concatenate([
        train_data['paths'], 
        val_data['paths'], 
        test_data['paths']
    ])
    all_labels = np.concatenate([
        train_data['labels'],
        val_data['labels'], 
        test_data['labels']
    ])
    
    return all_paths, all_labels

def run_optimized_pipeline():
    """Run the complete optimized pipeline"""
    
    print("🚀 RUNNING OPTIMIZED AI DETECTION PIPELINE")
    print("=" * 60)
    
    # Setup
    create_feature_directories()
    start_time = time.time()
    
    # Load data
    print("📂 Loading image paths and labels...")
    image_paths, labels = load_image_paths_and_labels()
    print(f"   Loaded {len(image_paths)} images")
    
    # Extract basic features (keep existing - already fast)
    print("\n📊 Extracting basic features...")
    basic_start = time.time()
    # Your existing basic feature extraction code here
    basic_features = extract_basic_features(image_paths)  # Your existing function
    basic_time = time.time() - basic_start
    print(f"   ✅ Basic features: {basic_time:.1f}s ({len(image_paths)/basic_time:.1f} img/s)")
    
    # Extract optimized forensic features
    print("\n🔬 Extracting forensic features (OPTIMIZED)...")
    forensic_start = time.time()
    forensic_features = extract_forensic_features_parallel(image_paths)
    forensic_time = time.time() - forensic_start
    print(f"   ✅ Forensic features: {forensic_time:.1f}s ({len(image_paths)/forensic_time:.1f} img/s)")
    
    # Extract optimized deep learning features
    print("\n🧠 Extracting deep learning features (OPTIMIZED)...")
    deep_start = time.time()
    deep_features = extract_deep_features_optimized(image_paths)
    deep_time = time.time() - deep_start
    print(f"   ✅ Deep features: {deep_time:.1f}s ({len(image_paths)/deep_time:.1f} img/s)")
    
    # Combine all features
    print("\n🔗 Combining features...")
    fusion_start = time.time()
    
    # Ensure all features have same number of samples
    n_samples = len(image_paths)
    if basic_features.shape[0] != n_samples:
        print(f"   ⚠️  Basic features sample mismatch: {basic_features.shape[0]} vs {n_samples}")
    if forensic_features.shape[0] != n_samples:
        print(f"   ⚠️  Forensic features sample mismatch: {forensic_features.shape[0]} vs {n_samples}")
    if deep_features.shape[0] != n_samples:
        print(f"   ⚠️  Deep features sample mismatch: {deep_features.shape[0]} vs {n_samples}")
    
    # Combine features
    ultimate_features = np.concatenate([
        basic_features,
        forensic_features, 
        deep_features
    ], axis=1)
    
    fusion_time = time.time() - fusion_start
    print(f"   ✅ Feature fusion: {fusion_time:.1f}s")
    print(f"   📏 Final feature shape: {ultimate_features.shape}")
    
    # Save optimized features
    print("\n💾 Saving optimized features...")
    save_start = time.time()
    
    np.savez_compressed(
        "features/optimized/ultimate_features_optimized.npz",
        features=ultimate_features,
        labels=labels,
        paths=image_paths,
        basic_features=basic_features,
        forensic_features=forensic_features,
        deep_features=deep_features,
        feature_names=get_feature_names(),  # Your existing function
        metadata={
            'total_time': time.time() - start_time,
            'basic_time': basic_time,
            'forensic_time': forensic_time,
            'deep_time': deep_time,
            'fusion_time': fusion_time,
            'n_samples': n_samples,
            'n_features': ultimate_features.shape[1]
        }
    )
    
    save_time = time.time() - save_start
    print(f"   ✅ Saved features: {save_time:.1f}s")
    
    # Final performance report
    total_time = time.time() - start_time
    print("\n📈 PERFORMANCE SUMMARY")
    print("=" * 60)
    print(f"📊 Dataset: {n_samples:,} images")
    print(f"🎯 Features: {ultimate_features.shape[1]:,} per image")
    print(f"⏱️  Times:")
    print(f"   Basic features:     {basic_time:6.1f}s ({basic_time/60:5.1f} min)")
    print(f"   Forensic features:  {forensic_time:6.1f}s ({forensic_time/60:5.1f} min)")
    print(f"   Deep features:      {deep_time:6.1f}s ({deep_time/60:5.1f} min)")
    print(f"   Feature fusion:     {fusion_time:6.1f}s ({fusion_time/60:5.1f} min)")
    print(f"   TOTAL:              {total_time:6.1f}s ({total_time/60:5.1f} min)")
    
    # Compare with baseline
    baseline_total = 375  # minutes from your report
    speedup = (baseline_total * 60) / total_time
    print(f"\n🚀 OPTIMIZATION RESULTS:")
    print(f"   Baseline time:  {baseline_total} minutes (6.25 hours)")
    print(f"   Optimized time: {total_time/60:.1f} minutes ({total_time/3600:.1f} hours)")
    print(f"   Speedup:        {speedup:.1f}x faster")
    print(f"   Time saved:     {baseline_total - total_time/60:.1f} minutes")
    
    # Success criteria check
    target_time = 60 * 60  # 1 hour in seconds
    if total_time <= target_time:
        print(f"   ✅ SUCCESS: Under 1 hour target!")
    else:
        print(f"   ⚠️  Target missed by {(total_time - target_time)/60:.1f} minutes")
    
    return ultimate_features, labels, image_paths

if __name__ == "__main__":
    features, labels, paths = run_optimized_pipeline()
```

---

## 📋 TASK 5: Error Handling and Robustness

### Create Robust Error Handling
```python
# Create: error_handler.py
import logging
import traceback
from functools import wraps
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline_optimization.log'),
        logging.StreamHandler()
    ]
)

def handle_extraction_errors(func):
    """Decorator for handling extraction errors gracefully"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logging.error(f"Error in {func.__name__}: {str(e)}")
            logging.error(f"Traceback: {traceback.format_exc()}")
            
            # Return None or appropriate default value
            if 'extract' in func.__name__:
                return None
            else:
                raise e
    
    return wrapper

def validate_gpu_availability():
    """Check and log GPU availability"""
    import torch
    
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        
        logging.info(f"GPU Available: {gpu_name}")
        logging.info(f"GPU Memory: {gpu_memory:.1f} GB")
        logging.info(f"GPU Count: {gpu_count}")
        
        return True, gpu_memory
    else:
        logging.warning("No GPU available, using CPU")
        return False, 0

def check_system_resources():
    """Check system resources before starting"""
    import psutil
    
    # Check memory
    memory = psutil.virtual_memory()
    available_gb = memory.available / 1e9
    
    logging.info(f"Available RAM: {available_gb:.1f} GB")
    
    if available_gb < 4:
        logging.warning("Low memory available, consider reducing batch sizes")
    
    # Check CPU
    cpu_count = psutil.cpu_count()
    logging.info(f"CPU cores: {cpu_count}")
    
    return available_gb, cpu_count

def monitor_memory_usage(func):
    """Decorator to monitor memory usage"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        import psutil
        import gc
        
        # Get initial memory
        process = psutil.Process()
        mem_before = process.memory_info().rss / 1e6  # MB
        
        result = func(*args, **kwargs)
        
        # Force garbage collection
        gc.collect()
        
        # Get final memory
        mem_after = process.memory_info().rss / 1e6  # MB
        mem_delta = mem_after - mem_before
        
        logging.info(f"{func.__name__} memory usage: {mem_delta:+.1f} MB (total: {mem_after:.1f} MB)")
        
        return result
    
    return wrapper

# Usage examples:
@handle_extraction_errors
@monitor_memory_usage
def safe_extract_forensic_features_parallel(image_paths):
    return extract_forensic_features_parallel(image_paths)

@handle_extraction_errors 
@monitor_memory_usage
def safe_extract_deep_features_optimized(image_paths):
    return extract_deep_features_optimized(image_paths)
```

---

## 🎯 Final Implementation Checklist

### Before You Start:
- [ ] **Backup your current code** - Copy existing scripts to `backup/` folder
- [ ] **Test environment** - Ensure all dependencies installed
- [ ] **Check system resources** - RAM, GPU memory, CPU cores
- [ ] **Create test subset** - 100-200 images for initial testing

### Implementation Order:
1. [ ] **Create forensic_parallel.py** - Implement parallel forensic extraction
2. [ ] **Test forensic optimization** - Run on 100 images, verify 6x+ speedup  
3. [ ] **Create deep_learning_optimized.py** - Implement batch processing
4. [ ] **Test deep learning optimization** - Verify 6x+ speedup
5. [ ] **Add progress tracking** - Better user experience
6. [ ] **Create master pipeline** - Combine all optimizations
7. [ ] **Full dataset test** - Run on complete 2,190 images
8. [ ] **Validate feature quality** - Ensure no regression

### Success Criteria:
- [ ] **Total time < 60 minutes** (currently 375 minutes)
- [ ] **Forensic time < 35 minutes** (currently 192 minutes)
- [ ] **Deep learning time < 30 minutes** (currently 180 minutes)
- [ ] **Feature quality maintained** (correlation > 0.99)
- [ ] **100% success rate** maintained
- [ ] **Memory usage reasonable** (< 16GB peak)

### Expected Results:
- **6-8x speedup** in forensic feature extraction via parallelization
- **6-9x speedup** in deep learning via batch processing  
- **Overall 6x speedup** from 6+ hours to ~1 hour
- **Same feature quality** as original implementation
- **Better progress tracking** and error handling

---

## 🆘 Troubleshooting Guide

### Common Issues:
1. **Multiprocessing on Windows** - May need `if __name__ == "__main__":` guards
2. **GPU out of memory** - Reduce batch_size in deep learning extraction
3. **Too many open files** - Reduce num_workers in DataLoader
4. **Memory leaks** - Add garbage collection calls
5. **Import errors** - Ensure all new files are in Python path

### Performance Not Meeting Targets:
- **Profile your code** using `cProfile` to find remaining bottlenecks
- **Check CPU usage** - Should be near 100% during forensic extraction
- **Check GPU usage** - Should be high during deep learning extraction
- **Monitor memory** - Ensure no memory leaks slowing things down

Start with the forensic optimization first - it's your biggest bottleneck and will give you the most dramatic improvement!