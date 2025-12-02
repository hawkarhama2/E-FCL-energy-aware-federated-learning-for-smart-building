"""
Server script for distributed federated learning.
Start this before starting clients.
"""

import yaml
import torch
import argparse

from src.models.cnn_model import get_model
from src.data.data_loader import load_datasets, get_dataloader
from src.server.fl_server import get_strategy, get_evaluate_fn, start_server


def load_config(config_path: str = "config/config.yaml"):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="Federated Learning Server")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--address",
        type=str,
        default=None,
        help="Server address (overrides config)"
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

    # Load test dataset for centralized evaluation
    print(f"\nLoading {config['dataset']['name'].upper()} dataset for evaluation...")
    _, test_dataset = load_datasets(
        dataset_name=config['dataset']['name'],
        data_path=config['dataset']['data_path']
    )

    print(f"Test dataset size: {len(test_dataset)}")

    # Create test data loader
    test_loader = get_dataloader(
        dataset=test_dataset,
        batch_size=config['dataset']['batch_size'],
        shuffle=False,
        num_workers=config['dataset']['num_workers']
    )

    # Create model
    print(f"\nInitializing {config['model']['name'].upper()} model...")
    model = get_model(
        model_name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        input_channels=config['model']['input_channels']
    )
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

    # Get server address
    server_address = args.address if args.address else config['server']['address']

    # Start server
    print("\n" + "=" * 70)
    print("STARTING FEDERATED LEARNING SERVER")
    print("=" * 70)
    print(f"Server address: {server_address}")
    print(f"Number of rounds: {config['federated']['num_rounds']}")
    print(f"Waiting for at least {config['federated']['min_available_clients']} clients...")
    print("=" * 70 + "\n")

    start_server(
        server_address=server_address,
        num_rounds=config['federated']['num_rounds'],
        strategy=strategy,
    )

    print("\n" + "=" * 70)
    print("SERVER STOPPED")
    print("=" * 70)


if __name__ == "__main__":
    main()
