# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from .pack_dataset import PackDataset, pack_collate

try:
    from .lerobot_latent_dataset import MultiLatentLeRobotDataset
except ImportError:
    # lerobot is only required for raw LeRobot .pth datasets, not cached safetensors packs.
    MultiLatentLeRobotDataset = None

__all__ = [
    'MultiLatentLeRobotDataset',
    'PackDataset',
    'pack_collate',
]
