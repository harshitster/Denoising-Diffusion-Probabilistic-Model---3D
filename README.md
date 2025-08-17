# Denoising Diffusion Probabilistic Model - 3D

A PyTorch implementation of Denoising Diffusion Probabilistic Models for 3D data generation, based on the paper ["Denoising Diffusion Probabilistic Models"](https://arxiv.org/pdf/2006.11239) by Ho et al.

## Overview

This repository provides a complete 3D implementation of DDPM with a volumetric U-Net architecture, featuring:

- **Forward diffusion process**: Gradually adds Gaussian noise to data
- **Reverse diffusion process**: Learns to denoise and generate new samples
- **3D U-Net architecture**: With attention mechanisms and residual connections
- **Flexible noise scheduling**: Linear and cosine (TODO) schedules
- **Training and sampling utilities**: Complete pipeline for model training and inference

## Architecture

### Core Components

- **`kernel.py`**: Implements the diffusion kernel with noise scheduling and diffusion processes
- **`unet.py`**: 3D U-Net architecture with positional encoding and multi-head attention
- **`utils.py`**: Training and sampling utilities with checkpoint management

### Key Features

- **3D Convolutions**: Designed for volumetric data processing
- **Attention Mechanisms**: Multi-head self-attention in encoder, bottleneck, and decoder
- **Positional Encoding**: Sinusoidal embeddings for timestep conditioning
- **Checkpoint System**: Automatic model state saving and loading
- **Configurable Architecture**: Easy to modify channels, layers, and hyperparameters

## Installation

```bash
# Clone the repository
git clone <repository-url>/Denoising-Diffusion-Probabilistic-Model---3D.git
cd Denoising-Diffusion-Probabilistic-Model---3D

# Install dependencies
pip install torch numpy tqdm
```

## Usage

### Training

```python
from utils import Train
import torch

# Initialize training configuration
trainer = Train()

# Configure hyperparameters
trainer.n_timesteps = 1000
trainer.beta_start = 1e-4
trainer.beta_end = 0.02
trainer.schedule_type = 'linear'
trainer.in_channels = 1  # Adjust based on your data

trainer.n_epochs = 100
trainer.learning_rate = 1e-4
trainer.optimizer = torch.optim.Adam
trainer.loss_function = torch.nn.MSELoss()

trainer.checkpoint_dir = './checkpoints'
trainer.snapshot_freq = 10

# Train the model
trainer.train(data_loader)
```

### Sampling

```python
from utils import Sample

# Initialize sampling
sampler = Sample()

# Configure for sampling
sampler.n_timesteps = 1000
sampler.beta_start = 1e-4
sampler.beta_end = 0.02
sampler.schedule_type = 'linear'
sampler.in_channels = 1

# Generate samples
sample_size = (4, 1, 32, 32, 32)  # (batch, channels, depth, width, height)
generated_samples = sampler.sample(sample_size)
```

## Model Architecture

### U-Net Structure

The 3D U-Net consists of:

**Encoder (Downsample blocks)**:
- ResNet blocks with GroupNorm and SiLU activation
- Timestep embedding injection
- Multi-head self-attention
- Optional downsampling with stride-2 convolutions

**Bottleneck**:
- Two consecutive ResNet + Attention blocks
- Deepest feature processing

**Decoder (Upsample blocks)**:
- Transposed convolutions for upsampling
- Skip connections from encoder
- ResNet blocks with attention mechanisms

### Default Configuration

```python
down_channels = [32, 64, 128, 256]
up_channels = [512, 256, 128, 64]  # 2x down_channels (for skip connections)
bottleneck_channels = [256, 256]
d_model = 64  # Timestep embedding dimension
n_heads = 8   # Multi-head attention heads
n_groups = 8  # GroupNorm groups
```

## Diffusion Process

### Forward Process (Noise Addition)

```
q(x_t | x_{t-1}) = N(x_t; √(1-β_t) x_{t-1}, β_t I)
```

### Reverse Process (Denoising)

```
p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), Σ_θ(x_t, t))
```

The model learns to predict the noise ε that was added to the original data.

## File Structure

```
├── kernel.py          # Diffusion kernel and noise scheduling
├── unet.py            # 3D U-Net architecture
├── utils.py           # Training and sampling utilities
└── README.md          # This file
```

## Hyperparameters

### Diffusion Schedule
- `n_timesteps`: Number of diffusion steps (default: 1000)
- `beta_start`: Initial noise level (default: 1e-4)
- `beta_end`: Final noise level (default: 0.02)
- `schedule_type`: 'linear' or 'cosine' (cosine TODO)

### Model Architecture
- `down_channels`: Channel progression in encoder
- `n_heads`: Number of attention heads
- `n_groups`: GroupNorm group count
- `d_model`: Timestep embedding dimension

### Training
- `learning_rate`: Adam optimizer learning rate
- `n_epochs`: Training epochs
- `snapshot_freq`: Checkpoint saving frequency

## Implementation Notes

### Key Differences from Standard 2D DDPM

This implementation is specifically designed for 3D volumetric data:

1. **3D Convolutions**: All convolutions use `Conv3d` for volumetric data processing
2. **3D Attention Reshaping**: Spatial dimensions (D×W×H) are flattened for attention computation
3. **3D Skip Connections**: Proper handling of volumetric feature concatenation
4. **3D Upsampling/Downsampling**: Uses ConvTranspose3d and strided Conv3d for spatial resolution changes

### Memory Considerations for 3D Processing

3D volumetric convolutions require significantly more memory than 2D operations. Consider:
- Reducing batch size
- Using gradient checkpointing
- Implementing mixed precision training

## Citation

If you use this implementation, please cite the original DDPM paper:

```bibtex
@misc{ho2020denoisingdiffusionprobabilisticmodels,
      title={Denoising Diffusion Probabilistic Models}, 
      author={Jonathan Ho and Ajay Jain and Pieter Abbeel},
      year={2020},
      eprint={2006.11239},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2006.11239}, 
}
```

## Acknowledgments

This implementation is based on the original DDPM paper by Ho et al. and various open-source implementations in the diffusion models community.