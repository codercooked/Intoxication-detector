"""
=============================================================================
TRAINING SCRIPT - Oculometric Intoxication Detection Model
=============================================================================
This script provides a complete training pipeline including:
- Dataset loading and preprocessing
- Data augmentation
- Training loop with validation
- Learning rate scheduling
- Model checkpointing
- TensorBoard logging

Author: ML Engineering Team
=============================================================================
"""

import os
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, random_split
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. Install with: pip install torch")

from model import (
    IntoxicationDetectionModel,
    IntoxicationLoss,
    ModelConfig,
    IntoxicationLevel
)

# =============================================================================
# LOGGING
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================

@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    
    # Data
    data_dir: str = "./data"
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    
    # Sequence parameters
    seq_length: int = 300  # 5 seconds at 60 FPS
    feature_dim: int = 64
    
    # Training
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_epochs: int = 5
    
    # Augmentation
    augment: bool = True
    noise_std: float = 0.02
    dropout_rate: float = 0.1
    time_mask_ratio: float = 0.1
    
    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_every: int = 5
    
    # Early stopping
    patience: int = 15
    min_delta: float = 0.001


# =============================================================================
# DATASET
# =============================================================================

class IntoxicationDataset(Dataset):
    """
    Dataset for intoxication detection training.
    
    Expected data format:
    - Each sample is a JSON file or NPZ file containing:
      - temporal_features: (seq_len, 64) array
      - gaze_sequence: (seq_len, 4) array  
      - pupil_sequence: (seq_len, 4) array
      - bac: float (0.0 - 0.4)
      - level: int (0-4)
      - confounds: list of active confound flags
    """
    
    def __init__(
        self,
        data_dir: str,
        seq_length: int = 300,
        augment: bool = False,
        noise_std: float = 0.02
    ):
        self.data_dir = Path(data_dir)
        self.seq_length = seq_length
        self.augment = augment
        self.noise_std = noise_std
        
        # Find all data files
        self.samples = []
        
        # Support multiple formats
        for ext in ['*.npz', '*.json']:
            self.samples.extend(list(self.data_dir.glob(f'**/{ext}')))
        
        if not self.samples:
            logger.warning(f"No data files found in {data_dir}")
            # Create synthetic data for demonstration
            self._create_synthetic_data()
        
        logger.info(f"Dataset initialized with {len(self.samples)} samples")
    
    def _create_synthetic_data(self):
        """Create synthetic training data for demonstration."""
        logger.info("Creating synthetic training data...")
        
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate synthetic samples
        num_samples = 1000
        
        for i in range(num_samples):
            # Random BAC level
            bac = np.random.choice([0.0, 0.0, 0.0, 0.02, 0.05, 0.08, 0.12])
            level = self._bac_to_level(bac)
            
            # Generate features that correlate with BAC
            temporal_features = self._generate_synthetic_features(bac)
            gaze_sequence = self._generate_synthetic_gaze(bac)
            pupil_sequence = self._generate_synthetic_pupil(bac)
            
            # Random confounds
            confounds = np.zeros(5)
            if np.random.random() < 0.1:
                confounds[np.random.randint(0, 5)] = 1
            
            # Save as NPZ
            filepath = self.data_dir / f"sample_{i:05d}.npz"
            np.savez(
                filepath,
                temporal_features=temporal_features,
                gaze_sequence=gaze_sequence,
                pupil_sequence=pupil_sequence,
                bac=bac,
                level=level,
                confounds=confounds
            )
            self.samples.append(filepath)
        
        logger.info(f"Created {num_samples} synthetic samples")
    
    def _bac_to_level(self, bac: float) -> int:
        """Convert BAC to impairment level."""
        if bac < 0.01:
            return 0  # SOBER
        elif bac < 0.04:
            return 1  # MINIMAL
        elif bac < 0.08:
            return 2  # MILD
        elif bac < 0.13:
            return 3  # IMPAIRED
        else:
            return 4  # SEVERE
    
    def _generate_synthetic_features(self, bac: float) -> np.ndarray:
        """Generate synthetic temporal features correlated with BAC."""
        features = np.random.randn(self.seq_length, 64) * 0.1
        
        # HGN features (indices 0-7) - increase with BAC
        features[:, 0] = 1.0 if bac > 0.06 else 0.0  # HGN detected
        features[:, 1] = max(0, 0.8 - bac * 5) + np.random.randn(self.seq_length) * 0.05  # Onset angle
        features[:, 2] = bac * 3 + np.random.randn(self.seq_length) * 0.1  # Amplitude
        features[:, 4] = min(1, bac * 8) + np.random.randn(self.seq_length) * 0.1  # HGN score
        
        # Saccade features (indices 8-15) - degrade with BAC
        features[:, 8] = max(0.1, 1 - bac * 2) + np.random.randn(self.seq_length) * 0.05  # Velocity
        features[:, 9] = min(1, bac * 3) + np.random.randn(self.seq_length) * 0.05  # Latency
        features[:, 11] = max(0.5, 1 - bac * 2) + np.random.randn(self.seq_length) * 0.05  # Accuracy
        
        # Pursuit features (indices 16-23)
        features[:, 16] = max(0.5, 1 - bac * 3) + np.random.randn(self.seq_length) * 0.05  # Gain
        
        # Blink features (indices 32-39)
        features[:, 33] = 0.5 + bac * 2 + np.random.randn(self.seq_length) * 0.1  # Blink rate
        features[:, 35] = min(0.5, bac * 2) + np.random.randn(self.seq_length) * 0.05  # PERCLOS
        
        return np.clip(features, 0, 1).astype(np.float32)
    
    def _generate_synthetic_gaze(self, bac: float) -> np.ndarray:
        """Generate synthetic gaze sequence."""
        gaze = np.zeros((self.seq_length, 4), dtype=np.float32)
        
        # Base smooth movement
        t = np.linspace(0, 10, self.seq_length)
        gaze[:, 0] = np.sin(t) * 20  # Yaw
        gaze[:, 1] = np.sin(t * 0.5) * 10  # Pitch
        
        # Add noise proportional to BAC (impaired = noisier)
        noise_scale = 1 + bac * 10
        gaze[:, 0] += np.random.randn(self.seq_length) * noise_scale
        gaze[:, 1] += np.random.randn(self.seq_length) * noise_scale * 0.5
        
        # Add nystagmus-like oscillations at high BAC
        if bac > 0.06:
            freq = 2 + np.random.random() * 2  # 2-4 Hz
            amplitude = bac * 3
            gaze[:, 0] += np.sin(t * freq * 2 * np.pi) * amplitude
        
        # Point of regard
        gaze[:, 2] = 0.5 + gaze[:, 0] / 60  # Normalized x
        gaze[:, 3] = 0.5 + gaze[:, 1] / 40  # Normalized y
        
        return gaze.astype(np.float32)
    
    def _generate_synthetic_pupil(self, bac: float) -> np.ndarray:
        """Generate synthetic pupil sequence."""
        pupil = np.zeros((self.seq_length, 4), dtype=np.float32)
        
        # Base pupil diameter (3-7mm)
        base_diameter = 4.5 + np.random.random() * 1
        
        # Both eyes similar with slight variation
        pupil[:, 0] = base_diameter + np.random.randn(self.seq_length) * 0.1  # Left
        pupil[:, 1] = base_diameter + np.random.randn(self.seq_length) * 0.1  # Right
        
        # Increased variability with BAC
        pupil[:, 0] += np.random.randn(self.seq_length) * bac * 2
        pupil[:, 1] += np.random.randn(self.seq_length) * bac * 2
        
        # Confidence (slightly lower at high BAC due to droopy eyelids)
        pupil[:, 2] = 0.9 - bac * 0.3 + np.random.randn(self.seq_length) * 0.05
        pupil[:, 3] = 0.9 - bac * 0.3 + np.random.randn(self.seq_length) * 0.05
        
        return np.clip(pupil, 0, 10).astype(np.float32)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        filepath = self.samples[idx]
        
        # Load data
        if filepath.suffix == '.npz':
            data = np.load(filepath)
            temporal_features = data['temporal_features']
            gaze_sequence = data['gaze_sequence']
            pupil_sequence = data['pupil_sequence']
            bac = float(data['bac'])
            level = int(data['level'])
            confounds = data['confounds']
        else:
            with open(filepath) as f:
                data = json.load(f)
            temporal_features = np.array(data['temporal_features'])
            gaze_sequence = np.array(data['gaze_sequence'])
            pupil_sequence = np.array(data['pupil_sequence'])
            bac = data['bac']
            level = data['level']
            confounds = np.array(data.get('confounds', [0, 0, 0, 0, 0]))
        
        # Ensure correct sequence length
        temporal_features = self._adjust_length(temporal_features)
        gaze_sequence = self._adjust_length(gaze_sequence)
        pupil_sequence = self._adjust_length(pupil_sequence)
        
        # Apply augmentation
        if self.augment:
            temporal_features, gaze_sequence, pupil_sequence = self._augment(
                temporal_features, gaze_sequence, pupil_sequence
            )
        
        # Convert to tensors
        return {
            'temporal_features': torch.tensor(temporal_features, dtype=torch.float32),
            'gaze_sequence': torch.tensor(gaze_sequence, dtype=torch.float32),
            'pupil_sequence': torch.tensor(pupil_sequence, dtype=torch.float32),
            'binary': torch.tensor(1 if bac >= 0.08 else 0, dtype=torch.long),
            'level': torch.tensor(level, dtype=torch.long),
            'bac': torch.tensor(bac, dtype=torch.float32),
            'confounds': torch.tensor(confounds, dtype=torch.float32)
        }
    
    def _adjust_length(self, arr: np.ndarray) -> np.ndarray:
        """Pad or truncate to target sequence length."""
        if len(arr) >= self.seq_length:
            return arr[:self.seq_length]
        else:
            padding = np.zeros((self.seq_length - len(arr), arr.shape[1]))
            return np.vstack([arr, padding])
    
    def _augment(
        self,
        temporal: np.ndarray,
        gaze: np.ndarray,
        pupil: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply data augmentation."""
        
        # Add Gaussian noise
        temporal = temporal + np.random.randn(*temporal.shape) * self.noise_std
        gaze = gaze + np.random.randn(*gaze.shape) * self.noise_std * 5
        pupil = pupil + np.random.randn(*pupil.shape) * self.noise_std
        
        # Random time masking (simulate blinks/occlusions)
        if np.random.random() < 0.3:
            mask_len = int(self.seq_length * 0.05)
            mask_start = np.random.randint(0, self.seq_length - mask_len)
            temporal[mask_start:mask_start + mask_len] = 0
            gaze[mask_start:mask_start + mask_len] = gaze[mask_start - 1]
        
        # Random temporal scaling (±10%)
        if np.random.random() < 0.3:
            scale = 0.9 + np.random.random() * 0.2
            indices = np.linspace(0, len(temporal) - 1, int(len(temporal) * scale))
            indices = np.clip(indices.astype(int), 0, len(temporal) - 1)
            temporal = temporal[indices]
            gaze = gaze[indices]
            pupil = pupil[indices]
            
            # Readjust length
            temporal = self._adjust_length(temporal)
            gaze = self._adjust_length(gaze)
            pupil = self._adjust_length(pupil)
        
        return temporal, gaze, pupil


# =============================================================================
# TRAINER
# =============================================================================

class Trainer:
    """
    Training manager for the intoxication detection model.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        device: torch.device
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Loss function
        self.criterion = IntoxicationLoss(
            label_smoothing=0.1,
            focal_gamma=2.0
        )
        
        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Scheduler
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2
        )
        
        # Tracking
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'learning_rate': []
        }
        
        # Checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0
        loss_components = {}
        num_batches = 0
        
        for batch in self.train_loader:
            # Move to device
            inputs = {
                'temporal_features': batch['temporal_features'].to(self.device),
                'gaze_sequence': batch['gaze_sequence'].to(self.device),
                'pupil_sequence': batch['pupil_sequence'].to(self.device)
            }
            
            targets = {
                'binary': batch['binary'].to(self.device),
                'level': batch['level'].to(self.device),
                'bac': batch['bac'].to(self.device),
                'confounds': batch['confounds'].to(self.device)
            }
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(**inputs)
            
            # Compute loss
            loss, loss_dict = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            for key, value in loss_dict.items():
                loss_components[key] = loss_components.get(key, 0) + value
            num_batches += 1
        
        # Average losses
        avg_loss = total_loss / num_batches
        for key in loss_components:
            loss_components[key] /= num_batches
        
        return {'loss': avg_loss, **loss_components}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0
        correct_binary = 0
        correct_level = 0
        total_samples = 0
        bac_errors = []
        
        for batch in self.val_loader:
            inputs = {
                'temporal_features': batch['temporal_features'].to(self.device),
                'gaze_sequence': batch['gaze_sequence'].to(self.device),
                'pupil_sequence': batch['pupil_sequence'].to(self.device)
            }
            
            targets = {
                'binary': batch['binary'].to(self.device),
                'level': batch['level'].to(self.device),
                'bac': batch['bac'].to(self.device),
                'confounds': batch['confounds'].to(self.device)
            }
            
            outputs = self.model(**inputs)
            loss, _ = self.criterion(outputs, targets)
            
            total_loss += loss.item() * len(batch['binary'])
            
            # Binary accuracy
            binary_pred = (torch.sigmoid(outputs['binary_logits']) > 0.5).long().squeeze()
            correct_binary += (binary_pred == targets['binary']).sum().item()
            
            # Level accuracy
            level_pred = outputs['level_logits'].argmax(dim=1)
            correct_level += (level_pred == targets['level']).sum().item()
            
            # BAC error
            if 'bac_mean' in outputs:
                bac_pred = outputs['bac_mean'].squeeze()
                bac_errors.extend((bac_pred - targets['bac']).abs().cpu().numpy())
            
            total_samples += len(batch['binary'])
        
        return {
            'loss': total_loss / total_samples,
            'binary_accuracy': correct_binary / total_samples,
            'level_accuracy': correct_level / total_samples,
            'bac_mae': np.mean(bac_errors) if bac_errors else 0
        }
    
    def train(self) -> Dict:
        """Full training loop."""
        logger.info("Starting training...")
        logger.info(f"Training samples: {len(self.train_loader.dataset)}")
        logger.info(f"Validation samples: {len(self.val_loader.dataset)}")
        logger.info(f"Device: {self.device}")
        
        for epoch in range(self.config.num_epochs):
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate()
            
            # Update scheduler
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]
            
            # Log progress
            logger.info(
                f"Epoch {epoch + 1}/{self.config.num_epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['binary_accuracy']:.2%} | "
                f"LR: {current_lr:.2e}"
            )
            
            # Track history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_accuracy'].append(val_metrics['binary_accuracy'])
            self.history['learning_rate'].append(current_lr)
            
            # Checkpointing
            if val_metrics['loss'] < self.best_val_loss - self.config.min_delta:
                self.best_val_loss = val_metrics['loss']
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_metrics, is_best=True)
            else:
                self.patience_counter += 1
            
            if (epoch + 1) % self.config.save_every == 0:
                self._save_checkpoint(epoch, val_metrics, is_best=False)
            
            # Early stopping
            if self.patience_counter >= self.config.patience:
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                break
        
        logger.info("Training complete!")
        logger.info(f"Best validation loss: {self.best_val_loss:.4f}")
        
        return self.history
    
    def _save_checkpoint(
        self,
        epoch: int,
        metrics: Dict,
        is_best: bool = False
    ):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config.__dict__
        }
        
        if is_best:
            path = self.checkpoint_dir / 'best_model.pth'
        else:
            path = self.checkpoint_dir / f'checkpoint_epoch_{epoch + 1}.pth'
        
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint: {path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train Intoxication Detection Model")
    parser.add_argument('--data-dir', type=str, default='./data',
                       help='Directory containing training data')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device (cuda/cpu/auto)')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                       help='Directory for checkpoints')
    
    args = parser.parse_args()
    
    if not TORCH_AVAILABLE:
        print("PyTorch is required for training. Install with: pip install torch")
        return
    
    # Configuration
    config = TrainingConfig(
        data_dir=args.data_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"""
╔═══════════════════════════════════════════════════════════════════╗
║         INTOXICATION DETECTION MODEL - TRAINING                   ║
╚═══════════════════════════════════════════════════════════════════╝

Configuration:
  Data Directory: {config.data_dir}
  Epochs: {config.num_epochs}
  Batch Size: {config.batch_size}
  Learning Rate: {config.learning_rate}
  Device: {device}
  Checkpoint Dir: {config.checkpoint_dir}
    """)
    
    # Create dataset
    full_dataset = IntoxicationDataset(
        data_dir=config.data_dir,
        seq_length=config.seq_length,
        augment=True
    )
    
    # Split dataset
    train_size = int(len(full_dataset) * config.train_split)
    val_size = int(len(full_dataset) * config.val_split)
    test_size = len(full_dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )
    
    # Disable augmentation for validation
    val_dataset.dataset.augment = False
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,  # Set > 0 for faster loading on Linux
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Create model
    model_config = ModelConfig()
    model = IntoxicationDetectionModel(model_config)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )
    
    # Train
    history = trainer.train()
    
    # Save final results
    results_path = Path(config.checkpoint_dir) / 'training_history.json'
    with open(results_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nTraining complete! Best model saved to: {config.checkpoint_dir}/best_model.pth")


if __name__ == "__main__":
    main()
