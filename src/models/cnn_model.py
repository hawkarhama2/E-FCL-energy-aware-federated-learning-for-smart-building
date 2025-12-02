"""
Simple CNN model for image classification tasks.
Suitable for MNIST, CIFAR-10, and similar datasets.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    A simple Convolutional Neural Network for image classification.

    Architecture:
    - 2 Convolutional layers with max pooling
    - 2 Fully connected layers
    - Dropout for regularization
    """

    def __init__(self, num_classes=10, input_channels=3):
        super(SimpleCNN, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # Pooling layer
        self.pool = nn.MaxPool2d(2, 2)

        # Fully connected layers
        # For CIFAR-10 (32x32): after 2 pooling layers -> 8x8
        # For MNIST (28x28): after 2 pooling layers -> 7x7
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # Convolutional layers with ReLU and pooling
        x = self.pool(F.relu(self.conv1(x)))  # Output: (batch, 32, H/2, W/2)
        x = self.pool(F.relu(self.conv2(x)))  # Output: (batch, 64, H/4, W/4)

        # Flatten the output
        x = x.view(x.size(0), -1)

        # Fully connected layers with dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class SimpleMLPForMNIST(nn.Module):
    """
    A simple Multi-Layer Perceptron for MNIST dataset.
    Simpler and faster alternative to CNN for basic testing.
    """

    def __init__(self, num_classes=10):
        super(SimpleMLPForMNIST, self).__init__()

        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


def get_model(model_name='cnn', num_classes=10, input_channels=3):
    """
    Factory function to get model by name.

    Args:
        model_name: Name of the model ('cnn' or 'mlp')
        num_classes: Number of output classes
        input_channels: Number of input channels (3 for RGB, 1 for grayscale)

    Returns:
        PyTorch model
    """
    if model_name.lower() == 'cnn':
        return SimpleCNN(num_classes=num_classes, input_channels=input_channels)
    elif model_name.lower() == 'mlp':
        return SimpleMLPForMNIST(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
