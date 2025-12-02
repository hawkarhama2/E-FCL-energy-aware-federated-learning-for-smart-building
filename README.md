# E-FCL: Energy-Aware Federated Learning for Smart Buildings

A comprehensive federated learning system built with [Flower](https://flower.dev/) framework, designed for distributed machine learning with energy efficiency considerations for smart building applications.

## Overview

This project implements a complete federated learning system that can run in two modes:
- **Simulation Mode**: All clients run locally for testing and development
- **Distributed Mode**: Real distributed setup with separate server and clients

## Features

- **Multiple Datasets**: Support for CIFAR-10 and MNIST
- **Flexible Data Partitioning**: IID and non-IID (Dirichlet) distribution
- **Multiple FL Strategies**: FedAvg, FedAvgM, FedAdam
- **Configurable Architecture**: CNN and MLP models
- **Energy Monitoring Ready**: Infrastructure for energy consumption tracking
- **Easy Configuration**: YAML-based configuration system

## Project Structure

```
E-FCL-energy-aware-federated-learning-for-smart-building/
├── config/
│   └── config.yaml              # Main configuration file
├── src/
│   ├── models/
│   │   └── cnn_model.py         # Model definitions (CNN, MLP)
│   ├── data/
│   │   └── data_loader.py       # Dataset loading and partitioning
│   ├── client/
│   │   └── fl_client.py         # Flower client implementation
│   └── server/
│       └── fl_server.py         # Flower server implementation
├── simulate.py                  # Local simulation script
├── server.py                    # Distributed server script
├── client.py                    # Distributed client script
└── requirements.txt             # Python dependencies
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/E-FCL-energy-aware-federated-learning-for-smart-building.git
cd E-FCL-energy-aware-federated-learning-for-smart-building
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Option 1: Simulation Mode (Easiest)

Run federated learning with all clients on your local machine:

```bash
python simulate.py
```

This will:
- Load the dataset (CIFAR-10 by default)
- Create 10 virtual clients
- Train for 10 rounds
- Display progress and final accuracy

### Option 2: Distributed Mode

For real distributed federated learning:

1. **Start the server** (on the server machine):
```bash
python server.py
```

2. **Start clients** (on different machines or terminals):
```bash
# Client 0
python client.py --client-id 0

# Client 1 (in another terminal)
python client.py --client-id 1

# Client 2 (in another terminal)
python client.py --client-id 2
```

Each client will connect to the server and participate in federated training.

## Configuration

Edit `config/config.yaml` to customize your federated learning setup:

### Dataset Configuration

```yaml
dataset:
  name: "cifar10"  # Options: cifar10, mnist
  data_path: "./data"
  batch_size: 32
```

### Model Configuration

```yaml
model:
  name: "cnn"  # Options: cnn, mlp
  num_classes: 10
  input_channels: 3  # 3 for RGB, 1 for grayscale
```

### Federated Learning Parameters

```yaml
federated:
  num_clients: 10
  partition_type: "iid"  # Options: iid, non-iid
  alpha: 0.5  # For non-iid: smaller = more heterogeneous
  num_rounds: 10
  local_epochs: 1
  learning_rate: 0.01
  strategy: "fedavg"  # Options: fedavg, fedavgm, fedadam
```

## Usage Examples

### Example 1: Train on MNIST with MLP

1. Edit `config/config.yaml`:
```yaml
dataset:
  name: "mnist"

model:
  name: "mlp"
  input_channels: 1
```

2. Run simulation:
```bash
python simulate.py
```

### Example 2: Non-IID Data Distribution

1. Edit `config/config.yaml`:
```yaml
federated:
  partition_type: "non-iid"
  alpha: 0.1  # Highly non-iid
```

2. Run simulation:
```bash
python simulate.py
```

### Example 3: Custom Configuration File

```bash
python simulate.py --config my_config.yaml
```

### Example 4: Distributed with Custom Server Address

1. Start server on specific address:
```bash
python server.py --address 192.168.1.100:8080
```

2. Connect clients:
```bash
python client.py --client-id 0 --server 192.168.1.100:8080
```

## System Components

### 1. Data Management (`src/data/data_loader.py`)

- **Dataset Loading**: Automatic download and preprocessing
- **IID Partitioning**: Equal random distribution
- **Non-IID Partitioning**: Dirichlet distribution for heterogeneous data
- **DataLoader Creation**: Efficient batch processing

### 2. Model Architecture (`src/models/cnn_model.py`)

**SimpleCNN**:
- 2 convolutional layers (32, 64 filters)
- Max pooling
- 2 fully connected layers
- Dropout regularization

**SimpleMLPForMNIST**:
- 3 fully connected layers
- Suitable for flattened image data
- Faster training for simple datasets

### 3. Flower Client (`src/client/fl_client.py`)

Implements the Flower `NumPyClient` interface:
- `get_parameters()`: Extract model weights
- `set_parameters()`: Update model weights
- `fit()`: Local training
- `evaluate()`: Local evaluation

### 4. Flower Server (`src/server/fl_server.py`)

- **Strategy Management**: FedAvg, FedAvgM, FedAdam
- **Centralized Evaluation**: Server-side model testing
- **Aggregation**: Combine client updates

## Federated Learning Strategies

### FedAvg (Federated Averaging)
- Simple weighted average of client models
- Default and most commonly used
- Best for IID data

### FedAvgM (FedAvg with Momentum)
- Adds server-side momentum
- Better convergence in some scenarios
- Helps with non-IID data

### FedAdam (Federated Adam)
- Uses Adam optimizer on server
- Adaptive learning rates
- Good for challenging optimization landscapes

## Complete System Requirements

To build a production-ready federated learning system, you need:

### ✅ Already Implemented

1. **Core FL Framework**
   - Flower integration
   - Client-server architecture
   - Multiple aggregation strategies

2. **Data Management**
   - Dataset loading and partitioning
   - IID and non-IID distributions
   - Efficient data loaders

3. **Model Training**
   - Local training loops
   - Model parameter serialization
   - Gradient computation

4. **Configuration System**
   - YAML-based config
   - Easy parameter tuning
   - Multiple deployment modes

### 🚧 Additional Components Needed

5. **Security & Privacy**
   - [ ] Differential privacy mechanisms
   - [ ] Secure aggregation protocols
   - [ ] Client authentication
   - [ ] Encrypted communication (TLS/SSL)

6. **Energy Monitoring**
   - [ ] CPU/GPU power consumption tracking
   - [ ] Energy-aware client selection
   - [ ] Battery level monitoring (for mobile devices)
   - [ ] Carbon footprint estimation

7. **Performance Optimization**
   - [ ] Model compression techniques
   - [ ] Gradient compression
   - [ ] Asynchronous updates
   - [ ] Client sampling strategies

8. **Monitoring & Logging**
   - [ ] TensorBoard integration (basic structure exists)
   - [ ] Distributed logging system
   - [ ] Performance metrics tracking
   - [ ] Model versioning

9. **Fault Tolerance**
   - [ ] Client dropout handling
   - [ ] Checkpoint saving/loading
   - [ ] Network failure recovery
   - [ ] Model rollback mechanisms

10. **Production Deployment**
    - [ ] Docker containerization
    - [ ] Kubernetes orchestration
    - [ ] CI/CD pipelines
    - [ ] Load balancing
    - [ ] Auto-scaling

11. **Smart Building Integration**
    - [ ] IoT device interfaces
    - [ ] Real-time sensor data processing
    - [ ] Building management system APIs
    - [ ] Time-series data handling

12. **Testing & Validation**
    - [ ] Unit tests
    - [ ] Integration tests
    - [ ] Performance benchmarks
    - [ ] Security audits

## Energy-Aware Extensions

For smart building applications, consider implementing:

1. **Client Selection Based on Energy**
   - Prioritize clients with sufficient power
   - Avoid selecting battery-constrained devices
   - Schedule training during off-peak hours

2. **Adaptive Training**
   - Reduce local epochs for low-power devices
   - Dynamic batch size adjustment
   - Model pruning for resource-constrained clients

3. **Energy Monitoring Integration**
   ```python
   import psutil
   import py_cpuinfo

   # Track energy during training
   # Integrate with building management systems
   ```

## Troubleshooting

### Issue: CUDA out of memory
**Solution**: Reduce batch size in `config.yaml` or use CPU

### Issue: Clients can't connect to server
**Solution**:
- Check firewall settings
- Verify server address and port
- Ensure server is running before starting clients

### Issue: Dataset download fails
**Solution**:
- Check internet connection
- Manually download to `./data` directory
- Verify sufficient disk space

### Issue: Poor model accuracy
**Solution**:
- Increase number of rounds
- Increase local epochs
- Try different learning rate
- Use IID partitioning first to verify setup

## Performance Tips

1. **Use GPU if available**: Set `device: "cuda"` in config
2. **Increase batch size**: Faster training with more memory
3. **Parallel data loading**: Increase `num_workers` in config
4. **IID vs Non-IID**: IID usually trains faster and converges better

## Research & Development

This framework is suitable for:
- Federated learning research
- Privacy-preserving ML
- Edge computing experiments
- Smart building AI applications
- Distributed system testing

## Citation

If you use this code in your research, please cite:

```bibtex
@software{efcl2025,
  title={E-FCL: Energy-Aware Federated Learning for Smart Buildings},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/E-FCL-energy-aware-federated-learning-for-smart-building}
}
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with [Flower](https://flower.dev/) - A Friendly Federated Learning Framework
- Powered by [PyTorch](https://pytorch.org/) - Deep Learning Framework
- Datasets from [torchvision](https://pytorch.org/vision/)

## Contact

For questions and support, please open an issue on GitHub.

## Roadmap

- [ ] Add differential privacy
- [ ] Implement secure aggregation
- [ ] Add more datasets (ImageNet, custom datasets)
- [ ] Energy consumption tracking
- [ ] Real-time monitoring dashboard
- [ ] Docker deployment
- [ ] Mobile client support
- [ ] IoT device integration

---

**Happy Federated Learning!** 🚀
