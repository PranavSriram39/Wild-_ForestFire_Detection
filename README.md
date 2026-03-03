# Wild Forest Fire Detection

A machine learning-based system for detecting forest fires using computer vision and deep learning techniques. This project implements multiple algorithms including Support Vector Machines (SVM), VGG16-based CNN, and VGG19-based CNN with transfer learning for automated fire detection in images and videos.

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Models](#models)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Performance Metrics](#performance-metrics)
- [Requirements](#requirements)

## Project Overview

This project aims to automatically detect forest fires from image and video data using state-of-the-art deep learning techniques. The system compares multiple machine learning approaches:

1. **SVM (Support Vector Machine)** - Traditional ML approach using color features
2. **VGG-ReduceNet** - Proposed CNN architecture using VGG16 for transfer learning
3. **VGG-Extension** - Extended CNN architecture using VGG19 for enhanced performance

## Features

- **Multiple Algorithm Support**: Implements and compares SVM, VGG16-based, and VGG19-based models
- **Transfer Learning**: Leverages pre-trained ImageNet models (VGG16, VGG19) for improved performance
- **Data Preprocessing**: Automatic image resizing, normalization, and shuffling
- **Comprehensive Metrics**: Reports accuracy, precision, recall, and F1-score for each model
- **Confusion Matrix Visualization**: Displays model performance with visual confusion matrices
- **Batch Processing**: Processes both single images and video sequences

## Dataset

The dataset is organized into two main classes:

```
Dataset/
├── Fire/          # Images containing fire
└── No_Fire/       # Images without fire
```

**Data Processing:**
- All images are resized to 32×32 pixels
- Images are normalized (pixel values divided by 255)
- Dataset is split: 80% training, 20% testing
- Random shuffling applied for unbiased training

## Models

### 1. Support Vector Machine (SVM)
- **Kernel**: RBF (Radial Basis Function)
- **Features**: Flattened image pixels (32×32×3 = 3,072 features)
- **Purpose**: Baseline model for comparison with deep learning approaches

### 2. VGG-ReduceNet (Proposed)
- **Base Model**: VGG16 (pre-trained on ImageNet)
- **Architecture**:
  - VGG16 backbone (frozen layers for transfer learning)
  - 2 Convolution2D layers (32 filters, 1×1 kernel)
  - 2 MaxPooling layers
  - Flatten layer
  - Dense layer (256 units, ReLU activation)
  - Output layer (2 units, Softmax activation)
- **Training**: 20 epochs with batch size 64

### 3. VGG-Extension
- **Base Model**: VGG19 (pre-trained on ImageNet)
- **Architecture**: Similar to VGG-ReduceNet but uses deeper VGG19 backbone
- **Purpose**: Extended model for improved feature extraction and accuracy

## Installation

### Prerequisites
- Python 3.x
- Jupyter Notebook or JupyterLab
- Windows, Linux, or macOS

### Setup Steps

1. Clone the repository:
```bash
git clone https://github.com/PranavSriram39/Wild-_ForestFire_Detection.git
cd ForestFire
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

Or install packages individually:
```bash
pip install numpy==1.19.2
pip install pandas==0.25.3
pip install matplotlib==3.1.1
pip install keras==2.3.1
pip install tensorflow==1.14.0
pip install opencv-python==4.1.1.26
pip install scikit-learn==0.22.2.post1
pip install jupyter
```

3. Prepare the dataset:
   - Place fire images in `Dataset/Fire/`
   - Place non-fire images in `Dataset/No_Fire/`

## Usage

### Running the Project

#### Option 1: Using Batch File (Windows)
```bash
run.bat
```
This automatically launches Jupyter Notebook with the project environment.

#### Option 2: Manual Jupyter Launch
```bash
jupyter notebook
```

Then open `ForestFireDetection.ipynb` in your browser.

### Running Specific Tests

1. **Train and Test Models**:
   - Open and run `ForestFireDetection.ipynb` to train all three models
   - Models will be automatically saved in the `model/` directory

2. **Test individual algorithms**:
   - Run `testtrain.py` to test training pipeline on specific models
   - Run `test.py` to test fire detection on individual images

### Example Code

```python
import cv2
import numpy as np
from keras.models import Sequential
from keras.preprocessing import image

# Load trained model
from keras.applications import VGG16

# Load pre-processed image
img = cv2.imread('testImages/fire_image.jpg')
img = cv2.resize(img, (32, 32))
img = np.array(img).astype('float32') / 255.0

# Make prediction
prediction = model.predict(np.array([img]))
if prediction[0][1] > 0.5:
    print("Fire Detected!")
else:
    print("No Fire")
```

## Project Structure

```
ForestFire/
├── ForestFireDetection.ipynb      # Main Jupyter notebook with all models
├── ForestFireDetection.html        # HTML export of notebook
├── test.py                         # Image testing script
├── testtrain.py                    # Model training test script
├── run.bat                         # Windows batch file to start Jupyter
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── Dataset/
│   ├── Fire/                       # Fire images for training
│   └── No_Fire/                    # Non-fire images for training
├── model/                          # Pre-trained models
│   ├── vggnet_weights.hdf5        # VGG-ReduceNet weights
│   ├── extension_weights.hdf5     # VGG-Extension weights
│   ├── svm_model                  # SVM classifier (pickle)
│   ├── X.txt.npy                  # Processed dataset images
│   ├── Y.txt.npy                  # Processed dataset labels
│   └── vggnet_history.pckl        # Training history
├── testImages/                     # Sample images for testing
└── testVideos/                     # Sample videos for testing
```

## Performance Metrics

The project calculates and visualizes the following metrics for each model:

- **Accuracy**: Overall correct predictions ratio
- **Precision**: True positive rate among predicted positives
- **Recall**: True positive rate among actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of prediction results

## Key Technologies

- **Deep Learning Framework**: Keras/TensorFlow
- **Computer Vision**: OpenCV
- **Machine Learning**: scikit-learn
- **Numerical Computing**: NumPy
- **Data Visualization**: Matplotlib, Seaborn
- **Jupyter**: Interactive notebook environment

## Model Training

Models are trained with the following configuration:

| Parameter | Value |
|-----------|-------|
| Image Size | 32×32 pixels |
| Batch Size | 64 |
| Epochs | 20 |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Validation Split | 20% |
| Normalization | 0-1 range |

## Future Improvements

- Real-time video stream processing
- Mobile/edge device optimization
- Augmented dataset with more fire scenarios
- Comparison with state-of-the-art models (ResNet, EfficientNet)
- Explainability and visualization of detected fire regions
- API endpoint for integration with monitoring systems

## Author

**Pranav Sriram**

GitHub: [@PranavSriram39](https://github.com/PranavSriram39)

## License

This project is provided as-is for research and educational purposes.

## Acknowledgments

- VGG16 and VGG19 architectures from Oxford University
- ImageNet pre-trained weights from Keras/TensorFlow
- Fire detection methodology based on computer vision principles

---

## Notes

- Ensure you have sufficient GPU memory for training deep learning models
- Pre-trained models are saved to avoid retraining on subsequent runs
- Dataset processing is cached after first execution
- All images are preprocessed to 32×32 resolution for consistent model input

