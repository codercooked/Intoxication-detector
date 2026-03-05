# Oculometric Intoxication Detection System

A real-time AI system for detecting signs of alcohol-induced cognitive impairment through analysis of ocular biomarkers.

> ⚠️ **DISCLAIMER**: This system is for **research and educational purposes only**. It is NOT a substitute for professional medical assessment, breathalyzer testing, or legal blood alcohol content (BAC) determination. Do not use for legal, employment, or safety-critical decisions.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [System Architecture](#system-architecture)
- [Key Biomarkers](#key-biomarkers)
- [Hardware Requirements](#hardware-requirements)
- [Usage Guide](#usage-guide)
- [API Reference](#api-reference)
- [Training Your Own Model](#training-your-own-model)
- [Ethical Considerations](#ethical-considerations)
- [References](#references)

## Overview

This system analyzes video feeds of a user's eyes to detect physiological markers associated with alcohol intoxication. It uses a hybrid CNN-Transformer architecture to process temporal eye movement patterns and provide real-time impairment assessments.

### Key Capabilities

- **Real-time eye tracking** at 60+ FPS using MediaPipe
- **Multi-modal biomarker extraction**: HGN, saccades, smooth pursuit, PLR, blinks
- **Deep learning classification** using Transformer-based temporal modeling
- **Uncertainty quantification** with confidence intervals
- **Confound detection** for fatigue, medication, neurological conditions

## Features

| Feature | Description |
|---------|-------------|
| 👁️ **Eye Tracking** | MediaPipe-based face mesh with iris refinement |
| 📊 **Feature Extraction** | 64-dimensional temporal feature vectors |
| 🧠 **Deep Learning** | Hybrid CNN-Transformer architecture (~12M params) |
| 📈 **Real-time Visualization** | Live metrics, graphs, and detection results |
| 📝 **Result Logging** | JSON export of all detection results |
| ⚠️ **Confound Alerts** | Flags for fatigue, medication effects |

## Installation

### Prerequisites

- Python 3.9+
- Webcam (720p minimum, 60 FPS recommended)
- NVIDIA GPU (optional, for faster inference)

### Install Dependencies

```bash
# Clone or navigate to the project
cd intoxication_detector

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### GPU Support (Optional)

For CUDA acceleration:

```bash
# Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### Basic Usage

```bash
# Run with default webcam
python main.py

# Use specific camera
python main.py --camera 1

# Run without display (headless)
python main.py --no-display

# Load trained model weights
python main.py --model path/to/weights.pth
```

### Controls

| Key | Action |
|-----|--------|
| `q` | Quit application |
| `r` | Reset analysis |
| `s` | Save screenshot |

### Python API

```python
from eye_tracking import OculometricTracker, TemporalFeatureExtractor
from model import IntoxicationDetectionModel, ModelConfig

# Initialize components
tracker = OculometricTracker()
feature_extractor = TemporalFeatureExtractor(window_duration_s=5.0)

# Process video frame
eye_frame = tracker.process_frame(frame)
temporal_features = feature_extractor.add_frame(eye_frame)

# Load model and predict
model = IntoxicationDetectionModel(ModelConfig())
result = model.predict(temporal_features=features_tensor)

print(f"Impaired: {result.is_impaired}")
print(f"Probability: {result.impairment_probability:.1%}")
print(f"Estimated BAC: {result.estimated_bac:.3f}")
```

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         INPUT PIPELINE                                  │
│  [Camera] → [Face Detection] → [Eye Landmarks] → [Iris/Pupil Seg.]     │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     FEATURE EXTRACTION                                  │
│  [Gaze Estimation] → [Saccade Detection] → [Blink Analysis]            │
│  [Pupil Dynamics] → [HGN Detection] → [64-dim Feature Vector]          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    CLASSIFICATION MODEL                                 │
│  [CNN Encoders] → [Feature Fusion] → [Transformer] → [Output Heads]    │
│                                                                         │
│  Outputs:                                                              │
│  • Binary classification (impaired/not)                                │
│  • Impairment level (5 classes)                                        │
│  • BAC regression with confidence interval                             │
│  • Confound flags (fatigue, medication, etc.)                          │
│  • Uncertainty estimates                                               │
└─────────────────────────────────────────────────────────────────────────┘
```

## Key Biomarkers

### 1. Horizontal Gaze Nystagmus (HGN)

Involuntary jerking of the eyeball during lateral gaze. Alcohol causes:
- Earlier onset (< 45° from center)
- Increased amplitude
- Sustained nystagmus at maximum deviation

### 2. Saccadic Eye Movements

Rapid eye movements between fixation points. Alcohol causes:
- **Reduced peak velocity** (15-40% decrease at 0.08+ BAC)
- **Increased latency** (20-60ms delay)
- **Hypometric saccades** (undershooting targets)

### 3. Smooth Pursuit

Ability to track moving objects. Alcohol causes:
- **Reduced gain** (< 0.85 vs normal 0.95+)
- **Increased catch-up saccades**
- **Broken/"staccato" tracking**

### 4. Pupillary Light Reflex (PLR)

Pupil response to light changes. Alcohol causes:
- **Increased latency** (> 250ms vs normal 200ms)
- **Reduced constriction velocity**
- **Blunted constriction amplitude**

### 5. Blink Dynamics

Eyelid closure patterns. Alcohol causes:
- **Increased blink duration** (> 300ms vs normal 250ms)
- **Elevated PERCLOS** (> 15% eyes closed)
- **Irregular blink intervals**

## Hardware Requirements

### Minimum (Consumer)

| Component | Specification |
|-----------|---------------|
| Camera | 720p, 30 FPS, USB webcam |
| CPU | Intel i5 / AMD Ryzen 5 |
| RAM | 8 GB |
| Lighting | Standard indoor (100-500 lux) |

### Recommended (Research)

| Component | Specification |
|-----------|---------------|
| Camera | 1080p, 60 FPS, global shutter |
| GPU | NVIDIA RTX 3060+ (8GB VRAM) |
| CPU | Intel i7 / AMD Ryzen 7 |
| RAM | 16 GB |
| IR Illumination | 850nm LED array |

### Scientific-Grade

| Component | Specification |
|-----------|---------------|
| Camera | FLIR Blackfly S, 120 FPS, global shutter |
| GPU | NVIDIA RTX 4080+ |
| IR System | Dual wavelength (850nm + 940nm) |
| Calibration | Professional photometric setup |

## Usage Guide

### Camera Setup

1. Position camera 30-60 cm from face
2. Ensure even lighting (avoid backlighting)
3. Minimize head movement during analysis
4. Both eyes should be fully visible

### Interpretation Guidelines

| Impairment Level | BAC Range | Typical Signs |
|------------------|-----------|---------------|
| SOBER | 0.00 | Normal eye movements |
| MINIMAL | 0.01-0.03 | Subtle pursuit degradation |
| MILD | 0.04-0.07 | Noticeable saccade slowing |
| IMPAIRED | 0.08-0.12 | HGN onset, pursuit breakdown |
| SEVERE | 0.13+ | Pronounced all markers |

### Confidence Thresholds

- **> 90%**: High confidence result
- **70-90%**: Moderate confidence, consider confounds
- **< 70%**: Low confidence, result unreliable

## API Reference

### `OculometricTracker`

```python
tracker = OculometricTracker(
    max_num_faces=1,
    min_detection_confidence=0.7,
    refine_landmarks=True  # Enable iris tracking
)

eye_frame = tracker.process_frame(bgr_image, timestamp)
```

### `TemporalFeatureExtractor`

```python
extractor = TemporalFeatureExtractor(
    window_duration_s=5.0,
    sample_rate_hz=60.0
)

temporal_features = extractor.add_frame(eye_frame)
feature_vector = temporal_features.feature_vector  # np.array(64,)
```

### `IntoxicationDetectionModel`

```python
model = IntoxicationDetectionModel(ModelConfig())
model.load_state_dict(torch.load('weights.pth'))

result = model.predict(
    temporal_features=tensor,
    gaze_sequence=tensor,
    pupil_sequence=tensor
)
```

### `ModelOutput`

```python
@dataclass
class ModelOutput:
    is_impaired: bool
    impairment_probability: float
    impairment_level: IntoxicationLevel
    estimated_bac: float
    bac_confidence_interval: Tuple[float, float]
    epistemic_uncertainty: float
    aleatoric_uncertainty: float
    total_confidence: float
    confound_flags: Dict[str, float]
```

## Training Your Own Model

### Data Collection Protocol

1. **IRB Approval**: Obtain institutional review board approval
2. **Informed Consent**: All participants must consent
3. **Controlled Setting**: Standardized lighting, camera position
4. **BAC Verification**: Use certified breathalyzer for ground truth
5. **Demographic Diversity**: Age, ethnicity, eye color variation

### Training Script (Template)

```python
from model import IntoxicationDetectionModel, IntoxicationLoss, ModelConfig

# Initialize
config = ModelConfig()
model = IntoxicationDetectionModel(config)
loss_fn = IntoxicationLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# Training loop
for epoch in range(100):
    for batch in dataloader:
        outputs = model(**batch['inputs'])
        loss, loss_dict = loss_fn(outputs, batch['targets'])
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## Ethical Considerations

### ⚠️ Critical Limitations

1. **Not a Legal Standard**: This is NOT equivalent to breathalyzer or blood test
2. **False Positives**: Many conditions mimic intoxication signs:
   - Fatigue / sleep deprivation
   - Medications (antihistamines, sedatives)
   - Neurological conditions (MS, Parkinson's)
   - Eye conditions (nystagmus, strabismus)
   - Age-related changes
3. **False Negatives**: Some individuals show minimal eye signs even when impaired
4. **Bias Risk**: Model may perform differently across demographics

### Appropriate Use Cases

✅ Personal self-awareness tool  
✅ Research on oculomotor impairment  
✅ Educational demonstrations  

### Inappropriate Use Cases

❌ Legal evidence  
❌ Employment screening (without legal review)  
❌ Autonomous safety-critical decisions  
❌ Insurance assessment  

### Privacy Guidelines

- Process data on-device when possible
- Encrypt stored biometric data
- Implement automatic deletion
- Comply with GDPR/CCPA

## References

1. Komogortsev, O.V., & Karpov, A. (2013). Automated classification and scoring of smooth pursuit eye movements. *Behavior Research Methods*, 45(1), 203-215.

2. Marple-Horvat, D.E., et al. (2008). Alcohol impairs eye movements relevant for driving. *Vision Research*, 48(23), 2404-2414.

3. NHTSA (2018). *The Visual Detection of DWI Motorists*. DOT HS 808 654.

4. Whitmire, E., et al. (2021). Using Gaze and Pupil Dynamics for Alcohol Intoxication Detection. *Proceedings of ACM IMWUT*.

5. Lugaresi, C., et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. *arXiv:1906.08172*.

---

## License

This project is provided for research and educational purposes. See LICENSE file for details.

## Contributing

Contributions welcome! Please read CONTRIBUTING.md before submitting PRs.

## Contact

For questions or collaboration inquiries, please open a GitHub issue.
