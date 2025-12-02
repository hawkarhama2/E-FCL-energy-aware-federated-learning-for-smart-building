"""
Main script to run federated learning simulation.
All clients run locally on the same machine.
"""

import yaml
import torch
import argparse
from pathlib import Path

from src.models.cnn_model import get_model
from src.data.data_loader import load_datasets, partition_data, get_dataloader
from src.client.fl_client import create_client_fn
from src.server.fl_server import get_strategy, get_evaluate_fn, start_simulation


def load_config(config_path: str = "config/config.yaml"):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="Federated Learning Simulation")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    args = parser.parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}...")
    config = load_config(args.config)

    # Set random seed
    torch.manual_seed(config['system']['seed'])

    # Set device
    device = config['system']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU instead")
        device = 'cpu'

    print(f"Using device: {device}")

    # Load dataset
    print(f"\nLoading {config['dataset']['name'].upper()} dataset...")
    train_dataset, test_dataset = load_datasets(
        dataset_name=config['dataset']['name'],
        data_path=config['dataset']['data_path']
    )

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    # Partition training data among clients
    print(f"\nPartitioning data among {config['federated']['num_clients']} clients...")
    print(f"Partition type: {config['federated']['partition_type']}")

    client_datasets = partition_data(
        dataset=train_dataset,
        num_clients=config['federated']['num_clients'],
        partition_type=config['federated']['partition_type'],
        alpha=config['federated']['alpha']
    )

    # Print data distribution
    print("\nData distribution per client:")
    for i, client_data in enumerate(client_datasets):
        print(f"  Client {i}: {len(client_data)} samples")

    # Create data loaders for each client
    client_loaders = []
    for client_data in client_datasets:
        train_loader = get_dataloader(
            dataset=client_data,
            batch_size=config['dataset']['batch_size'],
            shuffle=True,
            num_workers=config['dataset']['num_workers']
        )
        client_loaders.append(train_loader)

    # Create test data loader (shared for evaluation)
    test_loader = get_dataloader(
        dataset=test_dataset,
        batch_size=config['dataset']['batch_size'],
        shuffle=False,
        num_workers=config['dataset']['num_workers']
    )

    # Create model factory function
    def model_fn():
        return get_model(
            model_name=config['model']['name'],
            num_classes=config['model']['num_classes'],
            input_channels=config['model']['input_channels']
        )

    # Create initial model for strategy
    print(f"\nInitializing {config['model']['name'].upper()} model...")
    model = model_fn()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create evaluation function
    evaluate_fn = get_evaluate_fn(
        model=model,
        test_loader=test_loader,
        device=device
    )

    # Create strategy
    print(f"\nSetting up {config['federated']['strategy'].upper()} strategy...")
    strategy = get_strategy(
        strategy_name=config['federated']['strategy'],
        model=model,
        fraction_fit=config['federated']['fraction_fit'],
        fraction_evaluate=config['federated']['fraction_evaluate'],
        min_fit_clients=config['federated']['min_fit_clients'],
        min_evaluate_clients=config['federated']['min_evaluate_clients'],
        min_available_clients=config['federated']['min_available_clients'],
        evaluate_fn=evaluate_fn,
    )

    # Create client function factory
    def client_fn(cid: str):
        """Create a client instance."""
        client_id = int(cid)
        return create_client_fn(
            model_fn=model_fn,
            train_loader=client_loaders[client_id],
            test_loader=test_loader,
            device=device,
            epochs=config['federated']['local_epochs'],
            learning_rate=config['federated']['learning_rate'],
        )(cid)

    # Start simulation
    print("\n" + "=" * 70)
    print("STARTING FEDERATED LEARNING SIMULATION")
    print("=" * 70)
    print(f"Number of clients: {config['federated']['num_clients']}")
    print(f"Number of rounds: {config['federated']['num_rounds']}")
    print(f"Local epochs per round: {config['federated']['local_epochs']}")
    print("=" * 70 + "\n")

    history = start_simulation(
        client_fn=client_fn,
        num_clients=config['federated']['num_clients'],
        num_rounds=config['federated']['num_rounds'],
        strategy=strategy,
    )

    print("\n" + "=" * 70)
    print("SIMULATION COMPLETE")
    print("=" * 70)

    # Print final results
    if history.metrics_centralized:
        final_accuracy = history.metrics_centralized['accuracy'][-1][1]
        print(f"\nFinal centralized test accuracy: {final_accuracy:.2f}%")

    return history


if __name__ == "__main__":
    main()
