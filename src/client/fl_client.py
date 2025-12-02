"""
Flower client implementation for federated learning.
"""

import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from collections import OrderedDict
from typing import Dict, List, Tuple
import time


class FlowerClient(fl.client.NumPyClient):
    """
    Flower client that trains a PyTorch model on local data.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        device: str = "cpu",
        epochs: int = 1,
        learning_rate: float = 0.01,
    ):
        """
        Initialize the Flower client.

        Args:
            model: PyTorch model to train
            train_loader: DataLoader for training data
            test_loader: DataLoader for test data
            device: Device to use ('cpu' or 'cuda')
            epochs: Number of local training epochs per round
            learning_rate: Learning rate for optimizer
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.epochs = epochs
        self.learning_rate = learning_rate

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.learning_rate,
            momentum=0.9,
            weight_decay=5e-4
        )

    def get_parameters(self, config: Dict) -> List[bytes]:
        """
        Get model parameters as a list of NumPy arrays.

        Args:
            config: Configuration dictionary

        Returns:
            List of model parameters
        """
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters: List[bytes]) -> None:
        """
        Set model parameters from a list of NumPy arrays.

        Args:
            parameters: List of model parameters
        """
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(
        self, parameters: List[bytes], config: Dict
    ) -> Tuple[List[bytes], int, Dict]:
        """
        Train the model on local data.

        Args:
            parameters: Model parameters from server
            config: Configuration dictionary

        Returns:
            Tuple of (updated parameters, number of samples, metrics)
        """
        # Set model parameters
        self.set_parameters(parameters)

        # Train the model
        print(f"[Client] Training for {self.epochs} epoch(s)...")
        train_loss, train_acc = self._train()

        # Return updated parameters and metrics
        return (
            self.get_parameters(config={}),
            len(self.train_loader.dataset),
            {"train_loss": float(train_loss), "train_accuracy": float(train_acc)},
        )

    def evaluate(
        self, parameters: List[bytes], config: Dict
    ) -> Tuple[float, int, Dict]:
        """
        Evaluate the model on local test data.

        Args:
            parameters: Model parameters from server
            config: Configuration dictionary

        Returns:
            Tuple of (loss, number of samples, metrics)
        """
        # Set model parameters
        self.set_parameters(parameters)

        # Evaluate the model
        loss, accuracy = self._test()

        return (
            float(loss),
            len(self.test_loader.dataset),
            {"accuracy": float(accuracy)},
        )

    def _train(self) -> Tuple[float, float]:
        """
        Train the model for one or more epochs.

        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for epoch in range(self.epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_total = 0

            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)

                # Zero gradients
                self.optimizer.zero_grad()

                # Forward pass
                output = self.model(data)
                loss = self.criterion(output, target)

                # Backward pass
                loss.backward()
                self.optimizer.step()

                # Track metrics
                epoch_loss += loss.item()
                _, predicted = output.max(1)
                epoch_correct += predicted.eq(target).sum().item()
                epoch_total += target.size(0)

            # Calculate epoch metrics
            avg_epoch_loss = epoch_loss / len(self.train_loader)
            epoch_accuracy = 100.0 * epoch_correct / epoch_total

            print(
                f"  Epoch {epoch + 1}/{self.epochs}: "
                f"Loss={avg_epoch_loss:.4f}, Accuracy={epoch_accuracy:.2f}%"
            )

            total_loss += avg_epoch_loss
            correct += epoch_correct
            total += epoch_total

        # Calculate overall metrics
        avg_loss = total_loss / self.epochs
        accuracy = 100.0 * correct / total

        return avg_loss, accuracy

    def _test(self) -> Tuple[float, float]:
        """
        Evaluate the model on test data.

        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)

                # Forward pass
                output = self.model(data)
                loss = self.criterion(output, target)

                # Track metrics
                total_loss += loss.item()
                _, predicted = output.max(1)
                correct += predicted.eq(target).sum().item()
                total += target.size(0)

        # Calculate metrics
        avg_loss = total_loss / len(self.test_loader)
        accuracy = 100.0 * correct / total

        print(f"[Client] Test: Loss={avg_loss:.4f}, Accuracy={accuracy:.2f}%")

        return avg_loss, accuracy


def create_client_fn(
    model_fn,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: str = "cpu",
    epochs: int = 1,
    learning_rate: float = 0.01,
):
    """
    Factory function to create a Flower client instance.

    Args:
        model_fn: Function that returns a fresh model instance
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data
        device: Device to use
        epochs: Local training epochs
        learning_rate: Learning rate

    Returns:
        Function that creates FlowerClient instances
    """

    def client_fn(cid: str) -> FlowerClient:
        """Create a Flower client."""
        model = model_fn()
        return FlowerClient(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=epochs,
            learning_rate=learning_rate,
        )

    return client_fn
