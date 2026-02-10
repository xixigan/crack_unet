# Crack Detection using U-Net

This project implements a deep learning-based crack detection system using U-Net architecture for semantic segmentation. The model is designed to identify and segment cracks in images, which is particularly useful for infrastructure inspection and maintenance applications.

## Features

- U-Net architecture for accurate crack segmentation
- Data augmentation techniques specifically tailored for crack detection
- Support for both standard U-Net and attention-gated U-Net variants
- Comprehensive training and evaluation pipeline
- TensorBoard integration for monitoring training progress
- Preprocessing with bilateral filtering for enhanced edge detection

## Architecture

The model uses a U-Net architecture with:
- Encoder-decoder structure with skip connections
- Double convolution blocks at each level
- Bilinear upsampling for smooth reconstruction
- Configurable input channels and number of classes

For improved attention to crack regions, an optional attention gate mechanism is implemented.

## Project Structure

```
crack_unet/
├── config.py              # Configuration file with hyperparameters
├── train.py               # Training script
├── predict.py             # Inference script
├── evaluate.py            # Evaluation script
├── split_dataset.py       # Dataset splitting utility
├── models/
│   └── unet.py           # U-Net implementation
├── dataset/
│   └── crack_dataset.py  # Dataset class with augmentations
├── utils/
│   ├── metrics.py        # Evaluation metrics
│   └── helpers.py        # Helper functions
├── data/                  # Directory for training data
├── checkpoints/           # Model checkpoints
├── logs/                  # TensorBoard logs
└── predictions/          # Prediction outputs
```

## Installation

1. Clone the repository
2. Install the required packages (see requirements.txt)
3. Prepare your dataset in the `data/` directory with subdirectories:
   - `data/images/` - Contains input images
   - `data/masks/` - Contains corresponding binary mask images

## Usage

### 1. Prepare Data
Place your images and corresponding masks in the appropriate directories:
- Images: `./data/images/`
- Masks: `./data/masks/`

### 2. Split Dataset
```bash
python split_dataset.py
```

### 3. Train Model
```bash
python train.py
```

### 4. Evaluate Model
```bash
python evaluate.py --model_path ./checkpoints/best_model.pth
```

### 5. Make Predictions
```bash
python predict.py --model_path ./checkpoints/best_model.pth --input_image path/to/image.jpg
```

## Configuration

All hyperparameters and paths are configured in `config.py`:
- Image dimensions (default: 512x512)
- Batch size (default: 4)
- Learning rate (default: 1e-4)
- Number of epochs (default: 100)
- Data paths

## Data Format

- Input images should be in RGB format
- Ground truth masks should be binary (0 for background, 255 for cracks)
- Image and mask filenames should match (e.g., image001.jpg and mask001.png)

## Metrics

The model is evaluated using:
- Intersection over Union (IoU)
- Dice coefficient
- Pixel accuracy
- Precision and recall
- F1 score

## Preprocessing

Images undergo the following preprocessing:
- Resizing to 512x512 (configurable)
- Normalization to [0, 1]
- Optional bilateral filtering for noise reduction
- Data augmentation during training (flips, rotations, brightness adjustments)

## Customization

To adapt this model for your specific use case:
1. Modify `config.py` to adjust hyperparameters
2. Update data paths to point to your dataset
3. Adjust the model architecture in `models/unet.py` if needed
4. Modify data augmentation in `dataset/crack_dataset.py`

## Results

The model outputs:
- Segmented crack masks
- Evaluation metrics saved to JSON
- Visualizations of predictions
- Training logs for TensorBoard

## Contributing

Feel free to submit issues and enhancement requests. Pull requests are welcome for bug fixes and improvements.

## License

This project is licensed under the MIT License - see the LICENSE file for details.