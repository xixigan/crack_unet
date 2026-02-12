# Crack Detection using U-Net

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D1.9-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Advanced Crack Detection System using U-Net Architecture for Semantic Segmentation**

</div>

## Overview

This project implements an advanced crack detection system using U-Net architecture for semantic segmentation. The model accurately identifies and segments cracks in images, making it particularly valuable for infrastructure inspection, quality control, and structural health monitoring applications.

## Features

- **U-Net Architecture**: Implements standard U-Net with skip connections for precise segmentation
- **Attention U-Net**: Optional attention-gated variant for improved crack localization
- **Comprehensive Pipeline**: Complete workflow from data preparation to model evaluation
- **Data Augmentation**: Advanced augmentation techniques tailored for crack detection
- **Multi-metric Evaluation**: IoU, Dice, precision, recall, and F1-score metrics
- **Visualization Tools**: Integrated prediction visualization and result analysis
- **Configurable Parameters**: Easy-to-modify hyperparameters and model configurations

## Architecture

The model utilizes a U-Net architecture featuring:
- Symmetric encoder-decoder structure with skip connections
- Double convolution blocks at each resolution level
- Bilinear upsampling for smooth reconstruction
- Configurable input channels and output classes
- Optional attention gates for enhanced feature selection

## Project Structure

```
crack_unet/
├── config.py              # Configuration file with hyperparameters
├── train.py               # Training script with validation loop
├── predict.py             # Inference script for single image prediction
├── evaluate.py            # Evaluation script with metric computation
├── split_dataset.py       # Dataset splitting utility
├── dataset.py             # Dataset class with augmentations
├── models/
│   └── unet.py           # U-Net implementation (standard + attention variants)
├── utils/
│   ├── metrics.py        # Evaluation metrics implementation
│   └── helpers.py        # Utility functions
├── data/                  # Directory for training data
├── checkpoints/           # Trained model checkpoints
├── logs/                  # TensorBoard logs
├── predictions/           # Prediction outputs
├── evaluate/              # Evaluation results and metrics
└── requirements.txt       # Project dependencies
```

## Installation

### Prerequisites

- Python 3.7 or higher
- CUDA-compatible GPU (recommended for training)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd crack_unet
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Prepare your dataset in the `data/` directory:
```
data/
├── images/    # Original images (.jpg, .png)
└── masks/     # Binary mask images (.jpg, .png)
```

## Usage

### 1. Dataset Preparation

Split your dataset into train/validation/test sets:
```bash
python split_dataset.py
```

### 2. Training

Start training the model:
```bash
python train.py
```

Training parameters can be adjusted in `config.py`.

### 3. Evaluation

Evaluate the trained model on test set:
```bash
python evaluate.py --model_path ./checkpoints/best_model.pth
```

### 4. Prediction

Perform inference on a single image:
```bash
python predict.py --model_path ./checkpoints/best_model.pth --input_image path/to/image.jpg
```

## Configuration

Key parameters can be adjusted in `config.py`:

- `IMAGE_HEIGHT`, `IMAGE_WIDTH`: Input image dimensions (default: 512x512)
- `BATCH_SIZE`: Training batch size (default: 4)
- `LEARNING_RATE`: Initial learning rate (default: 1e-4)
- `NUM_EPOCHS`: Number of training epochs (default: 100)
- `INPUT_CHANNELS`: Number of input channels (default: 3 for RGB)
- `NUM_CLASSES`: Number of output classes (default: 1 for binary segmentation)

## Data Format

- **Input Images**: RGB format, any size (will be resized during preprocessing)
- **Ground Truth Masks**: Binary format (0 for background, 255 for cracks)
- **File Naming**: Image and mask files should have matching names (e.g., `image001.jpg` and `mask001.jpg`)

## Model Variants

The project supports multiple U-Net architectures:
- **Standard U-Net**: Basic U-Net with symmetric encoder-decoder
- **Attention U-Net**: Enhanced with attention gates for better feature selection

## Evaluation Metrics

Models are evaluated using multiple metrics:
- **IoU (Intersection over Union)**: Standard segmentation accuracy measure
- **Dice Coefficient**: Similar to IoU but more robust to class imbalance
- **Pixel Accuracy**: Overall pixel-level classification accuracy
- **Precision & Recall**: Per-class performance measures
- **F1-Score**: Harmonic mean of precision and recall

## Results

The system outputs:
- Segmented crack masks overlaid on original images
- Quantitative evaluation metrics in JSON format
- Training progress visualization via TensorBoard
- Prediction confidence maps

## Customization

To adapt this model for your specific use case:

1. **Modify Configuration**: Adjust parameters in `config.py`
2. **Update Model**: Modify architecture in `models/unet.py`
3. **Custom Augmentation**: Adjust techniques in `dataset.py`
4. **Evaluation Metrics**: Extend metrics in `utils/metrics.py`

## Performance Tips

- Use GPU acceleration for faster training and inference
- Adjust batch size based on available GPU memory
- Consider using mixed precision training for efficiency
- Fine-tune learning rate based on your dataset characteristics

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Inspired by the original U-Net paper by Ronneberger et al.
- Built with PyTorch and the deep learning community's contributions