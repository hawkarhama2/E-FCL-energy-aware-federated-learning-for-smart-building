"""
Flower server implementation for federated learning.
"""

import flwr as fl
from flwr.server.strategy import FedAvg, FedAvgM, FedAdam
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Tuple, Dict, List, Callable
from collections import OrderedDict


def get_parameters(model: nn.Module) -> List[bytes]:
    """
    Get model parameters as a list of NumPy arrays.

    Args:
        model: PyTorch model

    Returns:
        List of model parameters
    """
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters: List[bytes]) -> None:
    """
    Set model parameters from a list of NumPy arrays.

    Args:
        model: PyTorch model
        parameters: List of model parameters
    """
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def get_evaluate_fn(
    model: nn.Module,
    test_loader: DataLoader,
    device: str = "cpu"
) -> Callable:
    """
    Return an evaluation function for server-side evaluation.

    Args:
        model: PyTorch model
        test_loader: DataLoader for test data
        device: Device to use

    Returns:
        Evaluation function
    """

    def evaluate(
        server_round: int,
        parameters: fl.common.NDArrays,
        config: Dict[str, fl.common.Scalar],
    ) -> Optional[Tuple[float, Dict[str, fl.common.Scalar]]]:
        """
        Evaluate the global model on centralized test data.

        Args:
            server_round: Current round number
            parameters: Model parameters
            config: Configuration dictionary

        Returns:
            Tuple of (loss, metrics)
        """
        # Set model parameters
        set_parameters(model, parameters)

        # Evaluate
        model.to(device)
        model.eval()

        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)

                # Forward pass
                output = model(data)
                loss = criterion(output, target)

                # Track metrics
                total_loss += loss.item()
                _, predicted = output.max(1)
                correct += predicted.eq(target).sum().item()
                total += target.size(0)

        # Calculate metrics
        avg_loss = total_loss / len(test_loader)
        accuracy = 100.0 * correct / total

        print(
            f"[Server] Round {server_round} - "
            f"Centralized Test: Loss={avg_loss:.4f}, Accuracy={accuracy:.2f}%"
        )

        return avg_loss, {"accuracy": accuracy}

    return evaluate


def get_strategy(
    strategy_name: str,
    model: nn.Module,
    fraction_fit: float = 0.5,
    fraction_evaluate: float = 0.5,
    min_fit_clients: int = 2,
    min_evaluate_clients: int = 2,
    min_available_clients: int = 2,
    evaluate_fn: Optional[Callable] = None,
) -> fl.server.strategy.Strategy:
    """
    Get federated learning strategy by name.

    Args:
        strategy_name: Name of the strategy ('fedavg', 'fedavgm', 'fedadam')
        model: PyTorch model (for initial parameters)
        fraction_fit: Fraction of clients to sample for training
        fraction_evaluate: Fraction of clients to sample for evaluation
        min_fit_clients: Minimum number of clients for training
        min_evaluate_clients: Minimum number of clients for evaluation
        min_available_clients: Minimum number of available clients
        evaluate_fn: Optional centralized evaluation function

    Returns:
        Flower strategy
    """
    initial_parameters = fl.common.ndarrays_to_parameters(get_parameters(model))

    if strategy_name.lower() == "fedavg":
        return FedAvg(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            evaluate_fn=evaluate_fn,
            initial_parameters=initial_parameters,
        )
    elif strategy_name.lower() == "fedavgm":
        return FedAvgM(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            evaluate_fn=evaluate_fn,
            initial_parameters=initial_parameters,
            server_momentum=0.9,
        )
    elif strategy_name.lower() == "fedadam":
        return FedAdam(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            evaluate_fn=evaluate_fn,
            initial_parameters=initial_parameters,
            eta=1e-3,
            beta_1=0.9,
            beta_2=0.99,
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")


def start_server(
    server_address: str = "0.0.0.0:8080",
    num_rounds: int = 10,
    strategy: Optional[fl.server.strategy.Strategy] = None,
    config: Optional[fl.server.ServerConfig] = None,
):
    """
    Start the Flower server.

    Args:
        server_address: Server address (host:port)
        num_rounds: Number of federated learning rounds
        strategy: Federated learning strategy
        config: Server configuration
    """
    if config is None:
        config = fl.server.ServerConfig(num_rounds=num_rounds)

    print(f"[Server] Starting Flower server at {server_address}")
    print(f"[Server] Running for {num_rounds} rounds")

    fl.server.start_server(
        server_address=server_address,
        config=config,
        strategy=strategy,
    )


def start_simulation(
    client_fn: Callable,
    num_clients: int = 10,
    num_rounds: int = 10,
    strategy: Optional[fl.server.strategy.Strategy] = None,
):
    """
    Start Flower simulation (all clients run locally).

    Args:
        client_fn: Function to create client instances
        num_clients: Number of clients to simulate
        num_rounds: Number of federated learning rounds
        strategy: Federated learning strategy
    """
    print(f"[Simulation] Starting with {num_clients} clients for {num_rounds} rounds")

    # Start simulation
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )

    print("[Simulation] Complete!")
    return history
