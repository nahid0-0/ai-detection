"""
Unit tests for data preprocessing module
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import shutil
from PIL import Image

# Import the module to test
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.data_preprocessing.preprocess import DataPreprocessor


class TestDataPreprocessor:
    """Test cases for DataPreprocessor class."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_image(self, temp_dir):
        """Create a sample image for testing."""
        image_path = Path(temp_dir) / "test_image.jpg"
        
        # Create a simple test image
        img = Image.new('RGB', (512, 512), color='red')
        img.save(image_path)
        
        return image_path
    
    @pytest.fixture
    def preprocessor(self, temp_dir):
        """Create a DataPreprocessor instance for testing."""
        # Create a minimal config for testing
        config = {
            'data': {
                'raw_data_path': str(Path(temp_dir) / "raw"),
                'processed_data_path': str(Path(temp_dir) / "processed"),
                'datasets_path': str(Path(temp_dir) / "datasets"),
                'val_ratio': 0.15,
                'test_ratio': 0.15
            }
        }
        
        # Create directories
        for path in config['data'].values():
            Path(path).mkdir(parents=True, exist_ok=True)
        
        # Create a temporary config file
        config_path = Path(temp_dir) / "test_config.yaml"
        import yaml
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        
        return DataPreprocessor(str(config_path))
    
    def test_validate_image_valid(self, preprocessor, sample_image):
        """Test image validation with a valid image."""
        assert preprocessor.validate_image(sample_image) == True
    
    def test_validate_image_nonexistent(self, preprocessor):
        """Test image validation with a nonexistent file."""
        nonexistent_path = Path("/nonexistent/image.jpg")
        assert preprocessor.validate_image(nonexistent_path) == False
    
    def test_validate_image_too_small(self, preprocessor, temp_dir):
        """Test image validation with an image that's too small."""
        small_image_path = Path(temp_dir) / "small_image.jpg"
        
        # Create a very small image
        img = Image.new('RGB', (32, 32), color='blue')
        img.save(small_image_path)
        
        assert preprocessor.validate_image(small_image_path) == False
    
    def test_center_crop_resize(self, preprocessor):
        """Test center crop and resize functionality."""
        # Create a rectangular image
        img = Image.new('RGB', (800, 400), color='green')
        
        # Resize to square
        resized = preprocessor._center_crop_resize(img, (512, 512))
        
        assert resized.size == (512, 512)
        assert resized.mode == 'RGB'
    
    def test_standardize_image(self, preprocessor, sample_image):
        """Test image standardization."""
        target_size = (256, 256)
        standardized = preprocessor.standardize_image(sample_image, target_size)
        
        assert standardized is not None
        assert standardized.shape == (256, 256, 3)
        assert standardized.dtype == np.float32
        assert standardized.max() <= 1.0
        assert standardized.min() >= 0.0
    
    def test_detect_duplicates(self, preprocessor, temp_dir):
        """Test duplicate detection."""
        # Create identical images
        image1_path = Path(temp_dir) / "image1.jpg"
        image2_path = Path(temp_dir) / "image2.jpg"
        
        img = Image.new('RGB', (512, 512), color='red')
        img.save(image1_path)
        img.save(image2_path)
        
        # Create a different image
        image3_path = Path(temp_dir) / "image3.jpg"
        img2 = Image.new('RGB', (512, 512), color='blue')
        img2.save(image3_path)
        
        image_paths = [image1_path, image2_path, image3_path]
        unique_paths = preprocessor.detect_duplicates(image_paths)
        
        # Should detect the duplicate and keep only unique images
        assert len(unique_paths) == 2
    
    def test_create_dataset_splits(self, preprocessor, temp_dir):
        """Test dataset splitting functionality."""
        # Create test data
        image_paths = [Path(temp_dir) / f"image_{i}.jpg" for i in range(100)]
        labels = [0] * 50 + [1] * 50  # 50 real, 50 AI-generated
        
        # Create the images
        for path in image_paths:
            img = Image.new('RGB', (512, 512), color='red')
            img.save(path)
        
        splits = preprocessor.create_dataset_splits(image_paths, labels)
        
        # Check that splits are created
        assert 'train' in splits
        assert 'val' in splits
        assert 'test' in splits
        
        # Check that all data is accounted for
        total_samples = (len(splits['train']['paths']) + 
                        len(splits['val']['paths']) + 
                        len(splits['test']['paths']))
        assert total_samples == 100
        
        # Check stratification (approximately)
        train_real = np.sum(splits['train']['labels'] == 0)
        train_ai = np.sum(splits['train']['labels'] == 1)
        assert abs(train_real - train_ai) <= 5  # Allow small imbalance


if __name__ == "__main__":
    pytest.main([__file__]) 