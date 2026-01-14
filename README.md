# Keras Sequential vs Functional API

This repository demonstrates the difference between Keras Sequential and Functional APIs
through a practical MNIST digit classification example.

## Project Structure
notebooks/ # Experimental notebooks
src/ # Modular training and model code

## Model Architecture
- Batch Normalization
- Fully Connected Layers (512 → 256 → 128)
- Softmax Output

## Training
bash
python src/train.py

## Visualization
The model predictions can be visualized using matplotlib.

## Why Functional API?
Supports complex architectures
Enables multi-input/output models
Industry & research standard

## Results
Accuracy ~98% on MNIST after 5 epochs.

## Author
Moiz Ahmed Khan
