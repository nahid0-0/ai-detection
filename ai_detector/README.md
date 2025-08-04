# Hybrid AI Image Detection System

A comprehensive system for detecting AI-generated images using a hybrid approach combining deep learning and forensic analysis techniques.

## 🎯 Overview

This system implements a state-of-the-art approach to detect AI-generated images by combining:
- **Deep Learning Features**: Extracted from pre-trained CNN backbones
- **Forensic Analysis**: Noise patterns, texture analysis, frequency domain features
- **Ensemble Classification**: Multiple models for robust detection

## 📁 Project Structure

```
ai_detector/
├── data/                    # Data storage
│   ├── raw/                # Raw collected images
│   ├── processed/          # Preprocessed images
│   └── datasets/           # Final datasets
├── models/                 # Model storage
│   ├── pretrained/         # Pre-trained models
│   ├── trained/            # Trained models
│   └── checkpoints/        # Training checkpoints
├── features/               # Feature storage
│   ├── deep_learning/      # CNN features
│   ├── forensic/           # Forensic features
│   └── fusion/             # Combined features
├── src/                    # Source code
│   ├── data_preprocessing/ # Data pipeline
│   ├── feature_extraction/ # Feature extraction
│   ├── model_training/     # Training scripts
│   ├── evaluation/         # Evaluation tools
│   └── deployment/         # API and deployment
├── evaluation/             # Evaluation results
├── deployment/             # Deployment files
├── config/                 # Configuration files
├── tests/                  # Unit tests
├── notebooks/              # Jupyter notebooks
├── docs/                   # Documentation
└── scripts/                # Utility scripts
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd ai_detector

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Edit `config/config.yaml` to customize:
- Data paths and processing parameters
- Model architecture and training settings
- Feature extraction configurations
- Deployment settings

### 3. Data Collection

```bash
# Run data collection scripts
python scripts/collect_real_images.py
python scripts/collect_ai_images.py
```

### 4. Training

```bash
# Preprocess data
python src/data_preprocessing/preprocess.py

# Extract features
python src/feature_extraction/extract_features.py

# Train models
python src/model_training/train.py
```

### 5. Evaluation

```bash
# Run evaluation
python src/evaluation/evaluate.py
```

### 6. Deployment

```bash
# Start API server
python src/deployment/api.py
```

## 🔧 Key Features

### Deep Learning Features
- **Backbone Models**: EfficientNet-B4, ResNet-50, VGGFace
- **Multi-layer Extraction**: Features from multiple CNN layers
- **Transfer Learning**: Pre-trained on ImageNet with fine-tuning

### Forensic Analysis
- **Noise Estimation**: Wavelet-based and BM3D noise analysis
- **Texture Analysis**: LBP, GLCM, Gabor filters
- **Frequency Analysis**: FFT, DCT, wavelet decomposition
- **Spatial Consistency**: Shadow, lighting, perspective validation
- **Biometric Analysis**: Facial anatomy, hand proportions
- **Metadata Analysis**: EXIF data, compression artifacts

### Ensemble Classification
- **Multiple Classifiers**: XGBoost, Random Forest, SVM, Neural Networks
- **Weighted Voting**: Ensemble based on validation performance
- **Feature Selection**: Dimensionality reduction and importance analysis

## 📊 Performance Metrics

- **Accuracy**: >95% on balanced test sets
- **Cross-generator Generalization**: >90% on unseen generators
- **Inference Speed**: <500ms per image
- **False Positive Rate**: <5% on real images

## 🛡️ Robustness Features

- **Adversarial Training**: Robust against common attacks
- **Compression Robustness**: Works with various JPEG qualities
- **Resolution Robustness**: Handles different image sizes
- **Cross-domain Testing**: Evaluated on multiple image categories

## 📈 Monitoring and Maintenance

- **Performance Monitoring**: Track accuracy and inference time
- **Automated Retraining**: Trigger based on performance degradation
- **Adversarial Monitoring**: Detect systematic attack attempts
- **Continuous Learning**: Integrate new AI generation techniques

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 Documentation

- [Technical Documentation](docs/technical.md)
- [API Documentation](docs/api.md)
- [User Guide](docs/user_guide.md)
- [Research Paper](docs/research_paper.md)

## 🆘 Support

For support and questions:
- Create an issue in the repository
- Contact the development team
- Check the documentation

## 🙏 Acknowledgments

- Research community for foundational work in AI detection
- Open source contributors for various libraries and tools
- Dataset providers for training data

---

**Note**: This system is designed to detect AI-generated images but should be used responsibly and in accordance with applicable laws and regulations. 