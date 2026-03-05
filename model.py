"""
=============================================================================
INTOXICATION DETECTION MODEL - Hybrid CNN-Transformer Architecture
Oculometric Intoxication Detection System
=============================================================================
This module implements:
- Visual feature encoder (EfficientNet-style)
- Temporal sequence encoder (Transformer)
- Multi-task classification heads
- Uncertainty quantification

Author: ML Engineering Team (Computer Vision & Oculometrics)
PEP8 Compliant | PyTorch Implementation
=============================================================================
"""

import math
import logging
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List, Any
from enum import Enum

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch import Tensor
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for the intoxication detection model."""
    
    # Visual encoder
    eye_patch_size: int = 64
    visual_embed_dim: int = 128
    
    # Temporal encoder (Transformer)
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 600  # 10 seconds at 60 FPS
    
    # Feature dimensions
    temporal_feature_dim: int = 64
    pupil_feature_dim: int = 16
    gaze_feature_dim: int = 32
    
    # Output heads
    num_confound_classes: int = 5  # Fatigue, Medication, Neuro, Age, Other
    bac_regression: bool = True
    
    # Training
    label_smoothing: float = 0.1
    uncertainty_weight: float = 0.1


class IntoxicationLevel(Enum):
    """Intoxication level categories."""
    SOBER = 0
    MINIMAL = 1     # BAC 0.01-0.03
    MILD = 2        # BAC 0.04-0.07
    IMPAIRED = 3    # BAC 0.08-0.12
    SEVERE = 4      # BAC 0.13+


@dataclass
class ModelOutput:
    """Structured output from the intoxication model."""
    
    # Primary classification
    is_impaired: bool
    impairment_probability: float
    impairment_level: IntoxicationLevel
    
    # BAC estimation
    estimated_bac: float
    bac_confidence_interval: Tuple[float, float]
    
    # Uncertainty
    epistemic_uncertainty: float
    aleatoric_uncertainty: float
    total_confidence: float
    
    # Confound detection
    confound_flags: Dict[str, float]  # {confound_name: probability}
    
    # Raw logits for debugging
    raw_logits: Optional[np.ndarray] = None


# =============================================================================
# MODEL COMPONENTS
# =============================================================================

if TORCH_AVAILABLE:
    
    class PositionalEncoding(nn.Module):
        """
        Sinusoidal positional encoding for transformer.
        
        Adds temporal position information to sequence embeddings.
        """
        
        def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
            super().__init__()
            self.dropout = nn.Dropout(p=dropout)
            
            # Create positional encoding matrix
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
            )
            
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
            
            self.register_buffer('pe', pe)
        
        def forward(self, x: Tensor) -> Tensor:
            """
            Args:
                x: Tensor of shape (batch, seq_len, d_model)
            Returns:
                Tensor with positional encoding added
            """
            x = x + self.pe[:, :x.size(1), :]
            return self.dropout(x)
    
    
    class MBConvBlock(nn.Module):
        """
        Mobile Inverted Bottleneck Conv Block (EfficientNet-style).
        
        Used for efficient visual feature extraction from eye patches.
        """
        
        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            expand_ratio: int = 4,
            kernel_size: int = 3,
            stride: int = 1,
            se_ratio: float = 0.25
        ):
            super().__init__()
            
            hidden_dim = in_channels * expand_ratio
            self.use_residual = (in_channels == out_channels and stride == 1)
            
            layers = []
            
            # Expansion
            if expand_ratio != 1:
                layers.extend([
                    nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.SiLU(inplace=True)
                ])
            
            # Depthwise conv
            padding = (kernel_size - 1) // 2
            layers.extend([
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, padding,
                         groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(inplace=True)
            ])
            
            # Squeeze-and-Excitation
            se_channels = max(1, int(in_channels * se_ratio))
            layers.append(SqueezeExcite(hidden_dim, se_channels))
            
            # Projection
            layers.extend([
                nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            ])
            
            self.conv = nn.Sequential(*layers)
        
        def forward(self, x: Tensor) -> Tensor:
            if self.use_residual:
                return x + self.conv(x)
            return self.conv(x)
    
    
    class SqueezeExcite(nn.Module):
        """Squeeze-and-Excitation attention block."""
        
        def __init__(self, channels: int, se_channels: int):
            super().__init__()
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, se_channels, 1),
                nn.SiLU(inplace=True),
                nn.Conv2d(se_channels, channels, 1),
                nn.Sigmoid()
            )
        
        def forward(self, x: Tensor) -> Tensor:
            return x * self.se(x)
    
    
    class VisualEncoder(nn.Module):
        """
        Lightweight CNN for encoding eye patch images.
        
        Takes 64x64 grayscale or RGB eye patches and produces
        a fixed-size embedding vector.
        """
        
        def __init__(
            self,
            in_channels: int = 1,
            embed_dim: int = 128
        ):
            super().__init__()
            
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 32, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True)
            )
            
            # MBConv blocks
            self.blocks = nn.Sequential(
                MBConvBlock(32, 32, expand_ratio=1, stride=1),
                MBConvBlock(32, 64, expand_ratio=4, stride=2),
                MBConvBlock(64, 64, expand_ratio=4, stride=1),
                MBConvBlock(64, 128, expand_ratio=4, stride=2),
                MBConvBlock(128, 128, expand_ratio=4, stride=1),
                MBConvBlock(128, 256, expand_ratio=4, stride=2),
            )
            
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.project = nn.Linear(256, embed_dim)
        
        def forward(self, x: Tensor) -> Tensor:
            """
            Args:
                x: Eye patch tensor of shape (batch, channels, 64, 64)
            Returns:
                Embedding tensor of shape (batch, embed_dim)
            """
            x = self.stem(x)
            x = self.blocks(x)
            x = self.pool(x)
            x = x.flatten(1)
            x = self.project(x)
            return x
    
    
    class TemporalFeatureEncoder(nn.Module):
        """
        Encodes the temporal feature vectors extracted from eye tracking.
        
        Takes 64-dim feature vectors and projects to model dimension.
        """
        
        def __init__(
            self,
            input_dim: int = 64,
            output_dim: int = 256,
            hidden_dim: int = 128
        ):
            super().__init__()
            
            self.mlp = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, output_dim)
            )
        
        def forward(self, x: Tensor) -> Tensor:
            """
            Args:
                x: Feature tensor of shape (batch, seq_len, input_dim)
            Returns:
                Encoded tensor of shape (batch, seq_len, output_dim)
            """
            return self.mlp(x)
    
    
    class GazeEncoder(nn.Module):
        """
        Encodes gaze coordinate sequences.
        
        Uses 1D convolutions to capture local temporal patterns,
        then projects to model dimension.
        """
        
        def __init__(
            self,
            input_dim: int = 4,  # (yaw, pitch, por_x, por_y)
            output_dim: int = 256,
            hidden_dim: int = 64
        ):
            super().__init__()
            
            self.conv = nn.Sequential(
                nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
            )
            
            self.lstm = nn.LSTM(
                hidden_dim, hidden_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )
            
            self.project = nn.Linear(hidden_dim * 2, output_dim)
        
        def forward(self, x: Tensor) -> Tensor:
            """
            Args:
                x: Gaze tensor of shape (batch, seq_len, input_dim)
            Returns:
                Encoded tensor of shape (batch, seq_len, output_dim)
            """
            # Conv expects (batch, channels, seq_len)
            x = x.transpose(1, 2)
            x = self.conv(x)
            x = x.transpose(1, 2)
            
            # LSTM
            x, _ = self.lstm(x)
            x = self.project(x)
            
            return x
    
    
    class PupilEncoder(nn.Module):
        """
        Encodes pupil diameter time series.
        
        Captures pupil dynamics including:
        - Baseline diameter
        - Variability
        - Light reflex characteristics
        """
        
        def __init__(
            self,
            input_dim: int = 4,  # (left_d, right_d, left_conf, right_conf)
            output_dim: int = 256,
            hidden_dim: int = 32
        ):
            super().__init__()
            
            self.conv = nn.Sequential(
                nn.Conv1d(input_dim, hidden_dim, kernel_size=7, padding=3),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
            )
            
            self.project = nn.Linear(hidden_dim, output_dim)
        
        def forward(self, x: Tensor) -> Tensor:
            """
            Args:
                x: Pupil tensor of shape (batch, seq_len, input_dim)
            Returns:
                Encoded tensor of shape (batch, seq_len, output_dim)
            """
            x = x.transpose(1, 2)
            x = self.conv(x)
            x = x.transpose(1, 2)
            x = self.project(x)
            return x
    
    
    class TransformerEncoder(nn.Module):
        """
        Standard Transformer encoder for temporal sequence modeling.
        
        Uses multi-head self-attention to capture long-range
        dependencies in eye movement patterns.
        """
        
        def __init__(
            self,
            d_model: int = 256,
            n_heads: int = 8,
            n_layers: int = 4,
            d_ff: int = 1024,
            dropout: float = 0.1,
            max_seq_len: int = 600
        ):
            super().__init__()
            
            self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
            
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True  # Pre-LN for stability
            )
            
            self.encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=n_layers,
                norm=nn.LayerNorm(d_model)
            )
        
        def forward(
            self,
            x: Tensor,
            mask: Optional[Tensor] = None,
            src_key_padding_mask: Optional[Tensor] = None
        ) -> Tensor:
            """
            Args:
                x: Input tensor of shape (batch, seq_len, d_model)
                mask: Attention mask
                src_key_padding_mask: Padding mask for variable length sequences
            Returns:
                Encoded tensor of shape (batch, seq_len, d_model)
            """
            x = self.pos_encoding(x)
            x = self.encoder(x, mask=mask, src_key_padding_mask=src_key_padding_mask)
            return x
    
    
    class AttentionPooling(nn.Module):
        """
        Attention-weighted global pooling.
        
        Learns to weight sequence elements based on relevance
        for the final classification.
        """
        
        def __init__(self, d_model: int = 256):
            super().__init__()
            
            self.attention = nn.Sequential(
                nn.Linear(d_model, d_model // 4),
                nn.Tanh(),
                nn.Linear(d_model // 4, 1)
            )
        
        def forward(
            self,
            x: Tensor,
            mask: Optional[Tensor] = None
        ) -> Tuple[Tensor, Tensor]:
            """
            Args:
                x: Input tensor of shape (batch, seq_len, d_model)
                mask: Padding mask of shape (batch, seq_len), True for padding
            Returns:
                Pooled tensor of shape (batch, d_model)
                Attention weights of shape (batch, seq_len)
            """
            # Compute attention scores
            scores = self.attention(x).squeeze(-1)  # (batch, seq_len)
            
            if mask is not None:
                scores = scores.masked_fill(mask, float('-inf'))
            
            weights = F.softmax(scores, dim=-1)
            
            # Weighted sum
            pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
            
            return pooled, weights
    
    
    class IntoxicationHead(nn.Module):
        """
        Classification head for intoxication detection.
        
        Outputs:
        - Binary impairment classification
        - Multi-class impairment level
        - BAC regression (optional)
        """
        
        def __init__(
            self,
            d_model: int = 256,
            num_levels: int = 5,
            bac_regression: bool = True
        ):
            super().__init__()
            
            self.bac_regression = bac_regression
            
            # Binary classification (impaired vs not)
            self.binary_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d_model // 2, 1)
            )
            
            # Multi-class level classification
            self.level_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d_model // 2, num_levels)
            )
            
            # BAC regression
            if bac_regression:
                self.bac_head = nn.Sequential(
                    nn.Linear(d_model, d_model // 2),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(d_model // 2, 2)  # mean and log_var
                )
        
        def forward(self, x: Tensor) -> Dict[str, Tensor]:
            """
            Args:
                x: Pooled representation of shape (batch, d_model)
            Returns:
                Dictionary with classification outputs
            """
            outputs = {
                'binary_logits': self.binary_head(x),
                'level_logits': self.level_head(x)
            }
            
            if self.bac_regression:
                bac_out = self.bac_head(x)
                outputs['bac_mean'] = torch.sigmoid(bac_out[:, 0:1]) * 0.4  # BAC 0-0.4
                outputs['bac_log_var'] = bac_out[:, 1:2]
            
            return outputs
    
    
    class ConfoundHead(nn.Module):
        """
        Multi-label classification head for confounding factors.
        
        Detects potential confounds that may affect intoxication
        classification accuracy.
        """
        
        CONFOUND_NAMES = [
            'fatigue',
            'medication',
            'neurological',
            'age_related',
            'environmental'
        ]
        
        def __init__(
            self,
            d_model: int = 256,
            num_confounds: int = 5
        ):
            super().__init__()
            
            self.num_confounds = num_confounds
            
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d_model // 2, num_confounds)
            )
        
        def forward(self, x: Tensor) -> Tensor:
            """
            Args:
                x: Pooled representation of shape (batch, d_model)
            Returns:
                Confound logits of shape (batch, num_confounds)
            """
            return self.head(x)
    
    
    class UncertaintyHead(nn.Module):
        """
        Uncertainty quantification head.
        
        Estimates both epistemic (model) and aleatoric (data)
        uncertainty for the predictions.
        """
        
        def __init__(self, d_model: int = 256):
            super().__init__()
            
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model // 4),
                nn.GELU(),
                nn.Linear(d_model // 4, 2)  # epistemic, aleatoric
            )
        
        def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
            """
            Args:
                x: Pooled representation of shape (batch, d_model)
            Returns:
                epistemic_uncertainty: (batch, 1)
                aleatoric_uncertainty: (batch, 1)
            """
            out = self.head(x)
            epistemic = torch.sigmoid(out[:, 0:1])
            aleatoric = torch.sigmoid(out[:, 1:2])
            return epistemic, aleatoric


    # =========================================================================
    # MAIN MODEL
    # =========================================================================
    
    class IntoxicationDetectionModel(nn.Module):
        """
        Complete intoxication detection model.
        
        Architecture:
        1. Multi-stream input encoding:
           - Visual encoder for eye patches
           - Temporal feature encoder for pre-computed features
           - Gaze encoder for eye movement coordinates
           - Pupil encoder for pupil dynamics
        
        2. Feature fusion layer
        
        3. Transformer encoder for temporal modeling
        
        4. Attention pooling
        
        5. Multiple output heads:
           - Intoxication classification
           - Confound detection
           - Uncertainty estimation
        """
        
        def __init__(self, config: Optional[ModelConfig] = None):
            super().__init__()
            
            if config is None:
                config = ModelConfig()
            
            self.config = config
            
            # Input encoders
            self.visual_encoder = VisualEncoder(
                in_channels=1,
                embed_dim=config.visual_embed_dim
            )
            
            self.temporal_encoder = TemporalFeatureEncoder(
                input_dim=config.temporal_feature_dim,
                output_dim=config.d_model
            )
            
            self.gaze_encoder = GazeEncoder(
                input_dim=4,
                output_dim=config.d_model
            )
            
            self.pupil_encoder = PupilEncoder(
                input_dim=4,
                output_dim=config.d_model
            )
            
            # Feature fusion
            total_input_dim = (
                config.visual_embed_dim +
                config.d_model * 3  # temporal, gaze, pupil
            )
            self.fusion = nn.Linear(total_input_dim, config.d_model)
            self.fusion_norm = nn.LayerNorm(config.d_model)
            
            # Transformer encoder
            self.transformer = TransformerEncoder(
                d_model=config.d_model,
                n_heads=config.n_heads,
                n_layers=config.n_layers,
                d_ff=config.d_ff,
                dropout=config.dropout,
                max_seq_len=config.max_seq_len
            )
            
            # Pooling
            self.pool = AttentionPooling(config.d_model)
            
            # Output heads
            self.intoxication_head = IntoxicationHead(
                d_model=config.d_model,
                bac_regression=config.bac_regression
            )
            
            self.confound_head = ConfoundHead(
                d_model=config.d_model,
                num_confounds=config.num_confound_classes
            )
            
            self.uncertainty_head = UncertaintyHead(config.d_model)
            
            # Initialize weights
            self._init_weights()
            
            # Count parameters
            total_params = sum(p.numel() for p in self.parameters())
            trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
            logger.info(f"Model initialized: {total_params:,} parameters ({trainable_params:,} trainable)")
        
        def _init_weights(self):
            """Initialize model weights."""
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        
        def forward(
            self,
            eye_patches: Optional[Tensor] = None,
            temporal_features: Optional[Tensor] = None,
            gaze_sequence: Optional[Tensor] = None,
            pupil_sequence: Optional[Tensor] = None,
            padding_mask: Optional[Tensor] = None
        ) -> Dict[str, Tensor]:
            """
            Forward pass through the model.
            
            Args:
                eye_patches: (batch, seq_len, 1, 64, 64) - Eye patch images
                temporal_features: (batch, seq_len, 64) - Pre-computed features
                gaze_sequence: (batch, seq_len, 4) - Gaze coordinates
                pupil_sequence: (batch, seq_len, 4) - Pupil measurements
                padding_mask: (batch, seq_len) - True for padding positions
            
            Returns:
                Dictionary containing all model outputs
            """
            batch_size = None
            seq_len = None
            encoded_features = []
            
            # Visual encoding (if provided)
            if eye_patches is not None:
                batch_size, seq_len = eye_patches.shape[:2]
                # Reshape for batch processing
                patches_flat = eye_patches.view(-1, *eye_patches.shape[2:])
                visual_emb = self.visual_encoder(patches_flat)
                visual_emb = visual_emb.view(batch_size, seq_len, -1)
                encoded_features.append(visual_emb)
            
            # Temporal feature encoding
            if temporal_features is not None:
                if batch_size is None:
                    batch_size, seq_len = temporal_features.shape[:2]
                temp_emb = self.temporal_encoder(temporal_features)
                encoded_features.append(temp_emb)
            
            # Gaze encoding
            if gaze_sequence is not None:
                if batch_size is None:
                    batch_size, seq_len = gaze_sequence.shape[:2]
                gaze_emb = self.gaze_encoder(gaze_sequence)
                encoded_features.append(gaze_emb)
            
            # Pupil encoding
            if pupil_sequence is not None:
                if batch_size is None:
                    batch_size, seq_len = pupil_sequence.shape[:2]
                pupil_emb = self.pupil_encoder(pupil_sequence)
                encoded_features.append(pupil_emb)
            
            if not encoded_features:
                raise ValueError("At least one input must be provided")
            
            # Concatenate and fuse
            if len(encoded_features) > 1:
                combined = torch.cat(encoded_features, dim=-1)
            else:
                combined = encoded_features[0]
            
            # Handle dimension mismatch if not all inputs provided
            if combined.shape[-1] != self.fusion.in_features:
                # Pad with zeros to expected dimension
                padding = torch.zeros(
                    batch_size, seq_len,
                    self.fusion.in_features - combined.shape[-1],
                    device=combined.device
                )
                combined = torch.cat([combined, padding], dim=-1)
            
            fused = self.fusion(combined)
            fused = self.fusion_norm(fused)
            
            # Transformer encoding
            encoded = self.transformer(fused, src_key_padding_mask=padding_mask)
            
            # Attention pooling
            pooled, attention_weights = self.pool(encoded, mask=padding_mask)
            
            # Output heads
            intox_out = self.intoxication_head(pooled)
            confound_out = self.confound_head(pooled)
            epistemic, aleatoric = self.uncertainty_head(pooled)
            
            return {
                **intox_out,
                'confound_logits': confound_out,
                'epistemic_uncertainty': epistemic,
                'aleatoric_uncertainty': aleatoric,
                'attention_weights': attention_weights
            }
        
        def predict(
            self,
            **kwargs
        ) -> ModelOutput:
            """
            Make a prediction with post-processing.
            
            Returns structured ModelOutput object.
            """
            self.eval()
            with torch.no_grad():
                outputs = self.forward(**kwargs)
            
            # Process outputs
            binary_prob = torch.sigmoid(outputs['binary_logits']).item()
            level_probs = F.softmax(outputs['level_logits'], dim=-1)[0]
            level_idx = level_probs.argmax().item()
            
            # BAC
            bac_mean = outputs.get('bac_mean', torch.tensor([[0.0]]))[0, 0].item()
            bac_log_var = outputs.get('bac_log_var', torch.tensor([[0.0]]))[0, 0].item()
            bac_std = np.exp(0.5 * bac_log_var)
            
            # Confounds
            confound_probs = torch.sigmoid(outputs['confound_logits'])[0]
            confound_flags = {
                name: prob.item()
                for name, prob in zip(ConfoundHead.CONFOUND_NAMES, confound_probs)
            }
            
            # Uncertainty
            epistemic = outputs['epistemic_uncertainty'][0, 0].item()
            aleatoric = outputs['aleatoric_uncertainty'][0, 0].item()
            total_confidence = 1.0 - (epistemic + aleatoric) / 2
            
            return ModelOutput(
                is_impaired=binary_prob > 0.5,
                impairment_probability=binary_prob,
                impairment_level=IntoxicationLevel(level_idx),
                estimated_bac=bac_mean,
                bac_confidence_interval=(
                    max(0, bac_mean - 1.96 * bac_std),
                    min(0.4, bac_mean + 1.96 * bac_std)
                ),
                epistemic_uncertainty=epistemic,
                aleatoric_uncertainty=aleatoric,
                total_confidence=total_confidence,
                confound_flags=confound_flags,
                raw_logits=outputs['level_logits'][0].cpu().numpy()
            )


    # =========================================================================
    # LOSS FUNCTIONS
    # =========================================================================
    
    class IntoxicationLoss(nn.Module):
        """
        Multi-task loss for intoxication detection.
        
        Combines:
        - Binary classification loss (focal loss for class imbalance)
        - Multi-class level classification loss
        - BAC regression loss (with uncertainty weighting)
        - Confound classification loss
        - Uncertainty calibration loss
        """
        
        def __init__(
            self,
            label_smoothing: float = 0.1,
            focal_gamma: float = 2.0,
            uncertainty_weight: float = 0.1
        ):
            super().__init__()
            
            self.label_smoothing = label_smoothing
            self.focal_gamma = focal_gamma
            self.uncertainty_weight = uncertainty_weight
            
            self.bce = nn.BCEWithLogitsLoss(reduction='none')
            self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        
        def focal_loss(
            self,
            logits: Tensor,
            targets: Tensor
        ) -> Tensor:
            """Focal loss for handling class imbalance."""
            bce_loss = self.bce(logits, targets)
            probs = torch.sigmoid(logits)
            p_t = probs * targets + (1 - probs) * (1 - targets)
            focal_weight = (1 - p_t) ** self.focal_gamma
            return (focal_weight * bce_loss).mean()
        
        def forward(
            self,
            outputs: Dict[str, Tensor],
            targets: Dict[str, Tensor]
        ) -> Tuple[Tensor, Dict[str, float]]:
            """
            Compute total loss.
            
            Args:
                outputs: Model outputs dictionary
                targets: Dictionary containing:
                    - 'binary': (batch,) binary impairment labels
                    - 'level': (batch,) impairment level labels (0-4)
                    - 'bac': (batch,) BAC values
                    - 'confounds': (batch, num_confounds) binary confound labels
            
            Returns:
                total_loss: Combined loss scalar
                loss_dict: Dictionary of individual loss components
            """
            loss_dict = {}
            
            # Binary classification (focal loss)
            binary_loss = self.focal_loss(
                outputs['binary_logits'].squeeze(-1),
                targets['binary'].float()
            )
            loss_dict['binary'] = binary_loss.item()
            
            # Level classification
            level_loss = self.ce(outputs['level_logits'], targets['level'])
            loss_dict['level'] = level_loss.item()
            
            # BAC regression with uncertainty
            if 'bac_mean' in outputs and 'bac' in targets:
                bac_mean = outputs['bac_mean'].squeeze(-1)
                bac_log_var = outputs['bac_log_var'].squeeze(-1)
                
                # Negative log-likelihood with learned variance
                precision = torch.exp(-bac_log_var)
                bac_loss = 0.5 * (precision * (targets['bac'] - bac_mean)**2 + bac_log_var)
                bac_loss = bac_loss.mean()
                loss_dict['bac'] = bac_loss.item()
            else:
                bac_loss = 0.0
            
            # Confound classification
            if 'confounds' in targets:
                confound_loss = F.binary_cross_entropy_with_logits(
                    outputs['confound_logits'],
                    targets['confounds'].float()
                )
                loss_dict['confound'] = confound_loss.item()
            else:
                confound_loss = 0.0
            
            # Uncertainty regularization
            # Penalize overconfident wrong predictions
            uncertainty_loss = self._uncertainty_regularization(outputs, targets)
            loss_dict['uncertainty'] = uncertainty_loss.item() if isinstance(uncertainty_loss, Tensor) else 0.0
            
            # Combine losses
            total_loss = (
                1.0 * binary_loss +
                0.5 * level_loss +
                0.3 * bac_loss +
                0.2 * confound_loss +
                self.uncertainty_weight * uncertainty_loss
            )
            
            loss_dict['total'] = total_loss.item()
            
            return total_loss, loss_dict
        
        def _uncertainty_regularization(
            self,
            outputs: Dict[str, Tensor],
            targets: Dict[str, Tensor]
        ) -> Tensor:
            """
            Regularize uncertainty to be calibrated.
            
            High uncertainty should correlate with actual errors.
            """
            binary_pred = torch.sigmoid(outputs['binary_logits'].squeeze(-1))
            binary_target = targets['binary'].float()
            
            # Error magnitude
            error = torch.abs(binary_pred - binary_target)
            
            # Total uncertainty
            total_unc = (
                outputs['epistemic_uncertainty'].squeeze(-1) +
                outputs['aleatoric_uncertainty'].squeeze(-1)
            ) / 2
            
            # Loss: uncertainty should correlate with error
            # MSE between uncertainty and error magnitude
            return F.mse_loss(total_unc, error.detach())


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    
    if not TORCH_AVAILABLE:
        print("PyTorch not available. Please install with: pip install torch")
        exit(1)
    
    # Create model
    config = ModelConfig()
    model = IntoxicationDetectionModel(config)
    
    # Create dummy inputs
    batch_size = 4
    seq_len = 300  # 5 seconds at 60 FPS
    
    temporal_features = torch.randn(batch_size, seq_len, 64)
    gaze_sequence = torch.randn(batch_size, seq_len, 4)
    pupil_sequence = torch.randn(batch_size, seq_len, 4)
    
    # Forward pass
    outputs = model(
        temporal_features=temporal_features,
        gaze_sequence=gaze_sequence,
        pupil_sequence=pupil_sequence
    )
    
    print("\n=== Model Output Shapes ===")
    for key, value in outputs.items():
        if isinstance(value, Tensor):
            print(f"{key}: {value.shape}")
    
    # Make prediction
    single_output = model.predict(
        temporal_features=temporal_features[:1],
        gaze_sequence=gaze_sequence[:1],
        pupil_sequence=pupil_sequence[:1]
    )
    
    print("\n=== Prediction Result ===")
    print(f"Is Impaired: {single_output.is_impaired}")
    print(f"Impairment Probability: {single_output.impairment_probability:.2%}")
    print(f"Impairment Level: {single_output.impairment_level.name}")
    print(f"Estimated BAC: {single_output.estimated_bac:.3f}")
    print(f"BAC 95% CI: [{single_output.bac_confidence_interval[0]:.3f}, "
          f"{single_output.bac_confidence_interval[1]:.3f}]")
    print(f"Total Confidence: {single_output.total_confidence:.2%}")
    print(f"Confound Flags: {single_output.confound_flags}")
    
    # Create loss function and compute loss
    loss_fn = IntoxicationLoss()
    
    targets = {
        'binary': torch.randint(0, 2, (batch_size,)),
        'level': torch.randint(0, 5, (batch_size,)),
        'bac': torch.rand(batch_size) * 0.15,
        'confounds': torch.randint(0, 2, (batch_size, 5)).float()
    }
    
    total_loss, loss_dict = loss_fn(outputs, targets)
    
    print("\n=== Loss Components ===")
    for name, value in loss_dict.items():
        print(f"{name}: {value:.4f}")
