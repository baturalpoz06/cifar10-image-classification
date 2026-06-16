# CIFAR-10 Image Classification with a Custom CNN

A convolutional neural network (CNN) built and trained from scratch in PyTorch to classify images from the CIFAR-10 dataset into 10 categories. This project was developed as a hands-on study of the full deep learning pipeline: data loading, augmentation, model design, training, evaluation, and error analysis.

## Overview

The goal was to build an image classifier without relying on pre-trained models, in order to understand each component of a CNN and the techniques that improve its performance. The final model reaches **~81% test accuracy** on CIFAR-10.

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) consists of 60,000 32x32 color images across 10 classes:

`airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`

- 50,000 training images
- 10,000 test images

## Approach

The project was developed incrementally, measuring the effect of each improvement:

| Stage | Model | Technique | Test Accuracy |
|-------|-------|-----------|---------------|
| 1 | Simple CNN (2 conv layers) | Baseline | ~69% |
| 2 | Simple CNN | + Data augmentation | ~72% |
| 3 | Deeper CNN (6 conv layers) | + Batch normalization, dropout, augmentation | ~81% |

### Key techniques used

- **Data augmentation** (random horizontal flip, random crop) to reduce overfitting and improve generalization.
- **Batch normalization** after each convolutional layer to stabilize and speed up training.
- **Dropout** to prevent the model from over-relying on specific neurons.
- **Adam optimizer** with a learning rate of 0.001.

## Model Architecture

The final model (`BetterCNN`) consists of three convolutional blocks followed by fully connected layers:

- Block 1: 2x Conv(32) + BatchNorm + ReLU, MaxPool, Dropout
- Block 2: 2x Conv(64) + BatchNorm + ReLU, MaxPool, Dropout
- Block 3: 2x Conv(128) + BatchNorm + ReLU, MaxPool, Dropout
- Fully connected: 2048 -> 256 -> 10

## Results & Analysis

The model achieves ~81% accuracy on the test set (random guessing would be 10%).

### Error analysis

A confusion matrix revealed that the model's errors are **systematic and intuitive** rather than random. The most frequently confused classes were:

- **cat <-> dog** (visually similar furry animals)
- **horse <-> deer** (similar four-legged mammals in natural settings)
- **airplane <-> bird / ship** (similar backgrounds and silhouettes)

This indicates the model learned meaningful visual features, struggling only on genuinely similar categories.

### Real-world testing

The model was tested on personal photographs. A key observation: a cat photo with a **complex background** was misclassified as "deer", while a cat photo with a **clean background and close framing** was correctly classified as "cat" with 97% confidence. This demonstrated how sensitive the model is to image composition and how real-world data can differ from the training distribution.

## Files

- `cifar10_image_classification.ipynb` — full notebook with code, training, and analysis
- `cifar10_model.pth` — trained model weights

## How to Use the Trained Model

```python
import torch

# Recreate the model architecture (BetterCNN class from the notebook)
model = BetterCNN().to(device)

# Load the trained weights
model.load_state_dict(torch.load("cifar10_model.pth"))
model.eval()
```

## Tech Stack

- Python
- PyTorch
- torchvision
- scikit-learn (confusion matrix)
- matplotlib

## Future Improvements

- Use transfer learning with a pre-trained model (e.g. ResNet) to push accuracy higher
- Train on higher-resolution images
- Extend to object detection (locating objects within an image)
