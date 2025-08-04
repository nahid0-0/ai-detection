# AI-Generated Image Detection System

A hybrid AI image detection system that combines deep learning features with forensic analysis to distinguish between real and AI-generated images.

## 🎯 Project Overview

This system implements a comprehensive pipeline for detecting AI-generated images using:
- **Deep Learning Features**: Extracted from EfficientNet-B4 (2,400 dimensions)
- **Forensic Features**: Handcrafted features including noise analysis, texture analysis, and frequency domain features (108 dimensions)
- **Hybrid Approach**: Combines both feature types for robust detection

## 📊 Current Status

- ✅ **Phase 1-2**: Data Collection & Preprocessing Complete
- ✅ **Phase 3-4**: Feature Extraction Complete
- 🔄 **Phase 5**: Feature Fusion & Model Training (In Progress)
- ⏳ **Phase 6-8**: Evaluation & Deployment (Planned)

## 🏗️ Architecture

```
ai_detector/
├── data/
│   ├── raw/                 # Original collected data
│   ├── processed/           # Standardized images
│   └── datasets/            # Train/val/test splits
├── features/
│   ├── deep_learning/       # CNN features
│   └── forensic/            # Handcrafted features
├── src/
│   ├── data_preprocessing/  # Data processing modules
│   └── feature_extraction/  # Feature extraction modules
├── models/                  # Trained models (future)
├── evaluation/              # Evaluation metrics (future)
└── deployment/              # API deployment (future)
```

## 📈 Dataset Statistics

- **Total Images**: 2,190 (827 real + 1,363 AI-generated)
- **Feature Dimensions**: 2,508 total (2,400 deep + 108 forensic)
- **Processing Success Rate**: 97% (2,124/2,190 images)
- **Dataset Size**: ~500MB (optimized from 4.3GB)

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- 8GB+ RAM recommended
- 10GB+ storage space

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd ai_detector
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your data**
   - Place real images in `data/raw/real_images/`
   - Place AI-generated images in `data/raw/ai_images/`

### Usage

1. **Data Quality Assessment**
   ```bash
   python src/data_preprocessing/quality_assessment.py
   ```

2. **Data Preprocessing**
   ```bash
   python src/data_preprocessing/preprocess.py
   ```

3. **Deep Learning Feature Extraction**
   ```bash
   python src/feature_extraction/deep_features.py
   ```

4. **Forensic Feature Extraction**
   ```bash
   python src/feature_extraction/forensic_features.py
   ```

## 🔧 Features

### Deep Learning Features (2,400 dimensions)
- **Model**: EfficientNet-B4 (pretrained on ImageNet)
- **Layers**: Multiple intermediate layers for comprehensive feature extraction
- **Processing**: GPU-accelerated feature extraction

### Forensic Features (108 dimensions)
- **Noise Analysis**: Wavelet-based noise estimation, local variance
- **Frequency Domain**: FFT analysis, DCT coefficients
- **Texture Analysis**: Local Binary Patterns, GLCM features, Gabor filters
- **Edge Analysis**: Sobel, Canny, Laplacian edge detection
- **Color Analysis**: Channel statistics, correlations, histogram entropy
- **Metadata**: File size, format, compression estimation

## 📋 Requirements

```
# Core ML and Data Processing
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
opencv-python>=4.5.0
Pillow>=8.3.0

# Deep Learning
torch>=1.9.0
torchvision>=0.10.0

# Feature Extraction
scipy>=1.7.0
scikit-image>=0.18.0
pywt>=1.1.0

# Visualization
matplotlib>=3.4.0
seaborn>=0.11.0
plotly>=5.0.0

# Utilities
pyyaml>=5.4.0
tqdm>=4.62.0
```

## 📊 Performance

- **Data Processing**: ~2,190 images/hour
- **Deep Feature Extraction**: ~1.8 images/second
- **Forensic Feature Extraction**: ~0.34 images/second
- **Total Processing Time**: ~2 hours for complete pipeline

## 🔬 Technical Details

### Data Preprocessing
- **Resolution**: Standardized to 512×512 pixels
- **Format**: PNG for lossless processing
- **Splits**: 70% train, 15% validation, 15% test
- **Quality**: All images validated for integrity

### Feature Engineering
- **Deep Features**: Multi-layer CNN feature extraction
- **Forensic Features**: 6 categories of handcrafted features
- **Fusion**: Combined approach for robust detection
- **Dimensionality**: Optimized feature selection

## 📝 Documentation

- **REPORT.md**: Comprehensive implementation report
- **hybrid_ai_detection_guide.md**: Complete development guide
- **Code Comments**: Detailed inline documentation

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Based on research in AI image detection
- Uses state-of-the-art deep learning models
- Implements comprehensive forensic analysis techniques

## 📞 Contact

For questions or support, please open an issue on GitHub.

---

**Project Status**: Phase 4 Complete - Ready for Model Training
**Last Updated**: January 2025 