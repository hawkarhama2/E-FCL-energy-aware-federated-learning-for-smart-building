"""
Client script for distributed federated learning.
Start the server before running this.
"""

import yaml
import torch
import argparse
import flwr as fl

from src.models.cnn_model import get_model
from src.data.data_loader import load_datasets, partition_data, get_dataloader
from src.client.fl_client import FlowerClient


def load_config(config_path: str = "config/config.yaml"):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="Federated Learning Client")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--client-id",
        type=int,
        required=True,
        help="Client ID (0 to num_clients-1)"
    )
    parser.add_argument(
        "--server",
        type=str,
        default=None,
        help="Server address (overrides config)"
    )
    args = parser.parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}...")
    config = load_config(args.config)

    # Validate client ID
    if args.client_id < 0 or args.client_id >= config['federated']['num_clients']:
        raise ValueError(
            f"Client ID must be between 0 and {config['federated']['num_clients'] - 1}"
        )

    print(f"Starting Client {args.client_id}...")

    # Set random seed
    torch.manual_seed(config['system']['seed'] + args.client_id)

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

    # Partition training data among clients
    print(f"\nPartitioning data among {config['federated']['num_clients']} clients...")
    client_datasets = partition_data(
        dataset=train_dataset,
        num_clients=config['federated']['num_clients'],
        partition_type=config['federated']['partition_type'],
        alpha=config['federated']['alpha']
    )

    # Get this client's data
    client_train_data = client_datasets[args.client_id]
    print(f"Client {args.client_id} data size: {len(client_train_data)} samples")

    # Create data loaders
    train_loader = get_dataloader(
        dataset=client_train_data,
        batch_size=config['dataset']['batch_size'],
        shuffle=True,
        num_workers=config['dataset']['num_workers']
    )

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

    # Create Flower client
    client = FlowerClient(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=config['federated']['local_epochs'],
        learning_rate=config['federated']['learning_rate'],
    )

    # Get server address
    server_address = args.server if args.server else config['client']['server_address']

    # Start client
    print("\n" + "=" * 70)
    print(f"CONNECTING TO SERVER: {server_address}")
    print("=" * 70 + "\n")

    fl.client.start_numpy_client(
        server_address=server_address,
        client=client,
    )

    print("\n" + "=" * 70)
    print(f"CLIENT {args.client_id} FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()
