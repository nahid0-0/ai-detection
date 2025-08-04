import os
import random
import shutil
from pathlib import Path
import logging
from typing import List, Dict
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatasetSampler:
    """Sample a smaller dataset for faster processing and development."""
    
    def __init__(self, target_size_mb: int = 500):
        self.target_size_mb = target_size_mb
        self.target_size_bytes = target_size_mb * 1024 * 1024
        
    def get_file_size(self, file_path: Path) -> int:
        """Get file size in bytes."""
        return file_path.stat().st_size
    
    def sample_images(self, source_dir: Path, target_dir: Path, 
                     max_size_bytes: int, category_name: str) -> Dict:
        """Sample images from a directory until reaching target size."""
        if not source_dir.exists():
            logger.warning(f"Source directory {source_dir} does not exist")
            return {'sampled': 0, 'total_size': 0, 'files': []}
        
        # Get all image files
        image_files = list(source_dir.glob('*.jpg')) + list(source_dir.glob('*.jpeg')) + list(source_dir.glob('*.png'))
        image_files = [f for f in image_files if not f.name.startswith('.')]
        
        if not image_files:
            logger.warning(f"No image files found in {source_dir}")
            return {'sampled': 0, 'total_size': 0, 'files': []}
        
        # Shuffle files for random sampling
        random.shuffle(image_files)
        
        # Create target directory
        target_dir.mkdir(parents=True, exist_ok=True)
        
        sampled_files = []
        total_size = 0
        sampled_count = 0
        
        logger.info(f"Sampling {category_name} images...")
        
        for file_path in image_files:
            file_size = self.get_file_size(file_path)
            
            # Check if adding this file would exceed target size
            if total_size + file_size > max_size_bytes:
                break
            
            # Copy file to target directory
            target_file = target_dir / file_path.name
            try:
                shutil.copy2(file_path, target_file)
                sampled_files.append(str(target_file))
                total_size += file_size
                sampled_count += 1
                
                if sampled_count % 100 == 0:
                    logger.info(f"  Sampled {sampled_count} files ({total_size / (1024*1024):.1f} MB)")
                    
            except Exception as e:
                logger.error(f"Error copying {file_path}: {e}")
                continue
        
        logger.info(f"{category_name}: Sampled {sampled_count} files ({total_size / (1024*1024):.1f} MB)")
        
        return {
            'sampled': sampled_count,
            'total_size': total_size,
            'files': sampled_files
        }
    
    def create_sampled_dataset(self, raw_data_path: str, output_path: str, 
                              real_ratio: float = 0.5) -> Dict:
        """Create a sampled dataset with specified size distribution."""
        raw_path = Path(raw_data_path)
        output_path = Path(output_path)
        
        # Calculate target sizes for each category
        real_target_size = int(self.target_size_bytes * real_ratio)
        ai_target_size = self.target_size_bytes - real_target_size
        
        logger.info(f"Creating sampled dataset:")
        logger.info(f"  Target total size: {self.target_size_mb} MB")
        logger.info(f"  Real images target: {real_target_size / (1024*1024):.1f} MB")
        logger.info(f"  AI images target: {ai_target_size / (1024*1024):.1f} MB")
        
        # Sample real images
        real_source = raw_path / 'real_images'
        real_target = output_path / 'real_images'
        real_stats = self.sample_images(real_source, real_target, real_target_size, 'Real')
        
        # Sample AI images
        ai_source = raw_path / 'ai_images'
        ai_target = output_path / 'ai_images'
        ai_stats = self.sample_images(ai_source, ai_target, ai_target_size, 'AI')
        
        # Calculate actual total size
        total_size = real_stats['total_size'] + ai_stats['total_size']
        total_mb = total_size / (1024 * 1024)
        
        logger.info(f"\n=== SAMPLING SUMMARY ===")
        logger.info(f"Real images: {real_stats['sampled']} files ({real_stats['total_size'] / (1024*1024):.1f} MB)")
        logger.info(f"AI images: {ai_stats['sampled']} files ({ai_stats['total_size'] / (1024*1024):.1f} MB)")
        logger.info(f"Total: {real_stats['sampled'] + ai_stats['sampled']} files ({total_mb:.1f} MB)")
        logger.info(f"Sampled dataset saved to: {output_path}")
        
        return {
            'real_images': real_stats,
            'ai_images': ai_stats,
            'total_size_mb': total_mb,
            'total_files': real_stats['sampled'] + ai_stats['sampled']
        }

def main():
    """Main function to create sampled dataset."""
    parser = argparse.ArgumentParser(description='Sample a smaller dataset for development')
    parser.add_argument('--target-size', type=int, default=500, 
                       help='Target dataset size in MB (default: 500)')
    parser.add_argument('--real-ratio', type=float, default=0.5,
                       help='Ratio of real images (default: 0.5)')
    parser.add_argument('--raw-path', type=str, default='data/raw',
                       help='Path to raw data directory (default: data/raw)')
    parser.add_argument('--output-path', type=str, default='data/raw_sampled',
                       help='Path to output sampled data (default: data/raw_sampled)')
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Create sampler
    sampler = DatasetSampler(target_size_mb=args.target_size)
    
    # Create sampled dataset
    stats = sampler.create_sampled_dataset(
        raw_data_path=args.raw_path,
        output_path=args.output_path,
        real_ratio=args.real_ratio
    )
    
    print(f"\n✅ Sampled dataset created successfully!")
    print(f"📁 Location: {args.output_path}")
    print(f"📊 Total files: {stats['total_files']}")
    print(f"💾 Total size: {stats['total_size_mb']:.1f} MB")
    print(f"\nYou can now run preprocessing on this smaller dataset.")

if __name__ == "__main__":
    main() 