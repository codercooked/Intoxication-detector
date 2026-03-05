"""
Fast training script for CPU - uses a lighter model for demonstration.
"""

import os
import logging
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# LIGHTWEIGHT MODEL FOR FAST TRAINING
# =============================================================================

class LightweightIntoxicationModel(nn.Module):
    """
    A smaller, faster model for CPU training.
    Uses simple LSTM instead of Transformer for speed.
    """
    
    def __init__(
        self,
        temporal_dim: int = 64,
        gaze_dim: int = 4,
        pupil_dim: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 2
    ):
        super().__init__()
        
        # Feature encoders
        self.temporal_fc = nn.Linear(temporal_dim, hidden_dim)
        self.gaze_fc = nn.Linear(gaze_dim, hidden_dim // 2)
        self.pupil_fc = nn.Linear(pupil_dim, hidden_dim // 2)
        
        # LSTM for temporal modeling (much faster than Transformer on CPU)
        combined_dim = hidden_dim * 2
        self.lstm = nn.LSTM(
            input_size=combined_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1,
            bidirectional=True
        )
        
        # Output heads
        lstm_out_dim = hidden_dim * 2  # bidirectional
        
        self.binary_head = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1)
        )
        
        self.level_head = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 5)
        )
        
        self.bac_head = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Output 0-1, multiply by 0.4 for BAC
        )
        
        self.confound_head = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 5)
        )
        
        self.uncertainty_head = nn.Sequential(
            nn.Linear(lstm_out_dim, 2),
            nn.Sigmoid()
        )
        
        # Count params
        total = sum(p.numel() for p in self.parameters())
        logger.info(f"LightweightModel initialized: {total:,} parameters")
    
    def forward(
        self,
        temporal_features: torch.Tensor,
        gaze_sequence: torch.Tensor,
        pupil_sequence: torch.Tensor,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        batch_size, seq_len, _ = temporal_features.shape
        
        # Encode features
        temp_enc = F.relu(self.temporal_fc(temporal_features))  # (B, T, hidden)
        gaze_enc = F.relu(self.gaze_fc(gaze_sequence))  # (B, T, hidden/2)
        pupil_enc = F.relu(self.pupil_fc(pupil_sequence))  # (B, T, hidden/2)
        
        # Concatenate
        combined = torch.cat([temp_enc, gaze_enc, pupil_enc], dim=-1)  # (B, T, hidden*2)
        
        # LSTM
        lstm_out, _ = self.lstm(combined)  # (B, T, hidden*2)
        
        # Global pooling (mean over time)
        pooled = lstm_out.mean(dim=1)  # (B, hidden*2)
        
        # Output heads
        binary_logits = self.binary_head(pooled)
        level_logits = self.level_head(pooled)
        bac_pred = self.bac_head(pooled) * 0.4  # Scale to BAC range
        confound_logits = self.confound_head(pooled)
        uncertainty = self.uncertainty_head(pooled)
        
        return {
            'binary_logits': binary_logits,
            'level_logits': level_logits,
            'bac_mean': bac_pred,
            'bac_log_var': torch.zeros_like(bac_pred),
            'confound_logits': confound_logits,
            'epistemic_uncertainty': uncertainty[:, 0:1],
            'aleatoric_uncertainty': uncertainty[:, 1:2]
        }


# =============================================================================
# DATASET
# =============================================================================

class FastDataset(Dataset):
    """Fast dataset with shorter sequences for quick training."""
    
    def __init__(self, num_samples: int = 500, seq_len: int = 60):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.data = self._generate_data()
        logger.info(f"Generated {num_samples} training samples")
    
    def _generate_data(self):
        """Generate synthetic training data."""
        data = []
        
        for i in range(self.num_samples):
            # Random BAC - 70% sober, 30% various levels
            if np.random.random() < 0.7:
                bac = 0.0
            else:
                bac = np.random.choice([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15])
            
            # Generate features correlated with BAC
            sample = self._generate_sample(bac)
            sample['bac'] = bac
            sample['level'] = self._bac_to_level(bac)
            sample['binary'] = 1 if bac >= 0.08 else 0
            sample['confounds'] = np.zeros(5, dtype=np.float32)
            
            data.append(sample)
        
        return data
    
    def _bac_to_level(self, bac: float) -> int:
        if bac < 0.01: return 0
        elif bac < 0.04: return 1
        elif bac < 0.08: return 2
        elif bac < 0.13: return 3
        else: return 4
    
    def _generate_sample(self, bac: float):
        """Generate features that correlate with BAC level."""
        T = self.seq_len
        
        # Temporal features (64-dim)
        temporal = np.random.randn(T, 64).astype(np.float32) * 0.1
        
        # HGN indicators (increase with BAC)
        temporal[:, 0] = float(bac > 0.06)  # HGN detected
        temporal[:, 1:4] = bac * 2 + np.random.randn(T, 3) * 0.05
        
        # Saccade features (degrade with BAC)
        temporal[:, 8:12] = (1 - bac * 3) + np.random.randn(T, 4) * 0.05
        
        # Blink features
        temporal[:, 32:36] = 0.3 + bac * 2 + np.random.randn(T, 4) * 0.05
        
        # Pursuit gain
        temporal[:, 16] = max(0.3, 1 - bac * 4) + np.random.randn(T) * 0.05
        
        # Gaze sequence (4-dim: yaw, pitch, por_x, por_y)
        t = np.linspace(0, 5, T)
        gaze = np.zeros((T, 4), dtype=np.float32)
        gaze[:, 0] = np.sin(t) * 15  # Yaw movement
        gaze[:, 1] = np.sin(t * 0.5) * 8  # Pitch
        
        # Add noise proportional to BAC
        noise_level = 1 + bac * 15
        gaze[:, 0] += np.random.randn(T) * noise_level
        gaze[:, 1] += np.random.randn(T) * noise_level * 0.5
        
        # Add nystagmus-like oscillations at high BAC
        if bac > 0.05:
            freq = 3 + np.random.random() * 2
            gaze[:, 0] += np.sin(t * freq * 2 * np.pi) * (bac * 4)
        
        gaze[:, 2] = 0.5 + gaze[:, 0] / 50
        gaze[:, 3] = 0.5 + gaze[:, 1] / 30
        
        # Pupil sequence (4-dim: left_d, right_d, left_conf, right_conf)
        pupil = np.zeros((T, 4), dtype=np.float32)
        base_d = 4.0 + np.random.random()
        
        # Pupil size variation increases with BAC
        var_scale = 0.1 + bac * 0.5
        pupil[:, 0] = base_d + np.random.randn(T) * var_scale
        pupil[:, 1] = base_d + np.random.randn(T) * var_scale + 0.1
        
        # PLR slows with BAC
        pupil[:, 0] += np.sin(t * 0.2) * (0.3 + bac)
        pupil[:, 1] += np.sin(t * 0.2 + 0.1) * (0.3 + bac)
        
        pupil[:, 2] = 0.9 - bac * 0.2 + np.random.randn(T) * 0.05
        pupil[:, 3] = 0.9 - bac * 0.2 + np.random.randn(T) * 0.05
        
        return {
            'temporal': np.clip(temporal, -2, 2).astype(np.float32),
            'gaze': gaze.astype(np.float32),
            'pupil': pupil.astype(np.float32)
        }
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        return {
            'temporal_features': torch.tensor(sample['temporal']),
            'gaze_sequence': torch.tensor(sample['gaze']),
            'pupil_sequence': torch.tensor(sample['pupil']),
            'binary': torch.tensor(sample['binary'], dtype=torch.long),
            'level': torch.tensor(sample['level'], dtype=torch.long),
            'bac': torch.tensor(sample['bac'], dtype=torch.float32),
            'confounds': torch.tensor(sample['confounds'])
        }


# =============================================================================
# TRAINING
# =============================================================================

def train_model(
    num_epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    num_samples: int = 1000
):
    """Train the lightweight model."""
    
    print("""
╔═══════════════════════════════════════════════════════════════════╗
║       FAST TRAINING - Lightweight Intoxication Model              ║
╚═══════════════════════════════════════════════════════════════════╝
    """)
    
    device = torch.device('cpu')
    logger.info(f"Training on: {device}")
    
    # Create dataset
    dataset = FastDataset(num_samples=num_samples, seq_len=60)
    
    # Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    
    # Model
    model = LightweightIntoxicationModel(hidden_dim=64, num_layers=2)
    model.to(device)
    
    # Loss and optimizer
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # Training loop
    best_val_acc = 0
    checkpoint_dir = Path('./checkpoints')
    checkpoint_dir.mkdir(exist_ok=True)
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch in train_loader:
            optimizer.zero_grad()
            
            outputs = model(
                temporal_features=batch['temporal_features'].to(device),
                gaze_sequence=batch['gaze_sequence'].to(device),
                pupil_sequence=batch['pupil_sequence'].to(device)
            )
            
            # Loss
            loss_binary = bce(outputs['binary_logits'].squeeze(), batch['binary'].float().to(device))
            loss_level = ce(outputs['level_logits'], batch['level'].to(device))
            loss_bac = mse(outputs['bac_mean'].squeeze(), batch['bac'].to(device))
            
            loss = loss_binary + 0.5 * loss_level + 0.3 * loss_bac
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            
            # Accuracy
            pred = (torch.sigmoid(outputs['binary_logits']) > 0.5).long().squeeze()
            train_correct += (pred == batch['binary'].to(device)).sum().item()
            train_total += len(batch['binary'])
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        val_bac_error = 0
        
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    temporal_features=batch['temporal_features'].to(device),
                    gaze_sequence=batch['gaze_sequence'].to(device),
                    pupil_sequence=batch['pupil_sequence'].to(device)
                )
                
                loss_binary = bce(outputs['binary_logits'].squeeze(), batch['binary'].float().to(device))
                loss_level = ce(outputs['level_logits'], batch['level'].to(device))
                loss_bac = mse(outputs['bac_mean'].squeeze(), batch['bac'].to(device))
                
                val_loss += (loss_binary + 0.5 * loss_level + 0.3 * loss_bac).item()
                
                pred = (torch.sigmoid(outputs['binary_logits']) > 0.5).long().squeeze()
                val_correct += (pred == batch['binary'].to(device)).sum().item()
                val_total += len(batch['binary'])
                
                val_bac_error += (outputs['bac_mean'].squeeze() - batch['bac'].to(device)).abs().sum().item()
        
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        val_bac_mae = val_bac_error / val_total
        
        scheduler.step()
        
        logger.info(
            f"Epoch {epoch+1:2d}/{num_epochs} | "
            f"Train Loss: {train_loss/len(train_loader):.4f} | "
            f"Train Acc: {train_acc:.1%} | "
            f"Val Acc: {val_acc:.1%} | "
            f"BAC MAE: {val_bac_mae:.4f}"
        )
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'epoch': epoch
            }, checkpoint_dir / 'best_model.pth')
            logger.info(f"  ✓ New best model saved (Val Acc: {val_acc:.1%})")
    
    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'val_acc': val_acc,
        'epoch': num_epochs - 1
    }, checkpoint_dir / 'final_model.pth')
    
    print(f"""
╔═══════════════════════════════════════════════════════════════════╗
║                    TRAINING COMPLETE                               ║
╠═══════════════════════════════════════════════════════════════════╣
║  Best Validation Accuracy: {best_val_acc:>6.1%}                              ║
║  Model saved to: checkpoints/best_model.pth                       ║
╚═══════════════════════════════════════════════════════════════════╝
    """)
    
    return model


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--samples', type=int, default=1000)
    args = parser.parse_args()
    
    train_model(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_samples=args.samples
    )
