# Oculometric Intoxication Detection System
## Technical Specification Document

**Version:** 1.0  
**Author:** ML Engineering Team (Computer Vision & Oculometrics)  
**Date:** March 2026

---

## Table of Contents
1. [Executive Summary](#executive-summary)
2. [Key Biomarkers & Parameters](#key-biomarkers--parameters)
3. [Data Processing Pipeline](#data-processing-pipeline)
4. [Model Architecture](#model-architecture)
5. [Hardware Requirements](#hardware-requirements)
6. [Ethical & Accuracy Constraints](#ethical--accuracy-constraints)
7. [Implementation Roadmap](#implementation-roadmap)

---

## Executive Summary

This document outlines a comprehensive AI framework for detecting alcohol-induced cognitive impairment through real-time analysis of ocular biomarkers. The system leverages computer vision and deep learning to analyze video feeds of a user's eyes, extracting physiological markers that correlate with intoxication.

### Core Capabilities
- Real-time eye tracking at 60+ FPS
- Multi-modal biomarker extraction (HGN, saccades, PLR, blinks)
- Temporal pattern analysis via hybrid CNN-Transformer architecture
- Confidence scoring with uncertainty quantification
- Confound detection (fatigue, medication, neurological conditions)

---

## Key Biomarkers & Parameters

### 1. Horizontal Gaze Nystagmus (HGN)

| Metric | Description | Intoxication Signature |
|--------|-------------|------------------------|
| `hgn_onset_angle` | Angle at which nystagmus begins (degrees) | Earlier onset (<45°) indicates impairment |
| `hgn_amplitude` | Peak-to-peak oscillation magnitude (pixels/mm) | Increased amplitude with BAC |
| `hgn_frequency` | Oscillation frequency (Hz) | Typically 1-4 Hz, becomes irregular |
| `hgn_velocity` | Slow-phase velocity (°/s) | Asymmetry indicates vestibular dysfunction |
| `hgn_distinct_sustained` | Whether nystagmus is sustained at max deviation | Key legal threshold marker |

**Detection Method:**
```
HGN Score = α₁(onset_angle_deviation) + α₂(amplitude_ratio) + α₃(frequency_irregularity)
Where: α₁=0.4, α₂=0.35, α₃=0.25 (empirically derived weights)
```

### 2. Saccadic Eye Movements

| Metric | Description | Intoxication Signature |
|--------|-------------|------------------------|
| `saccade_peak_velocity` | Maximum velocity during saccade (°/s) | Reduced by 15-40% at 0.08+ BAC |
| `saccade_latency` | Reaction time to initiate saccade (ms) | Increased by 20-60ms |
| `saccade_accuracy` | Ratio of actual vs intended amplitude | Hypometric (undershooting) common |
| `saccade_main_sequence` | Velocity-amplitude relationship | Deviation from normal curve |
| `anti_saccade_error_rate` | Errors in looking opposite to stimulus | Significantly elevated (>50%) |

**Main Sequence Equation:**
```
V_peak = V_max × (1 - e^(-A/C))
Where: V_max ≈ 700°/s, C ≈ 7° for sober subjects
Intoxication flattens this relationship
```

### 3. Smooth Pursuit Eye Movements

| Metric | Description | Intoxication Signature |
|--------|-------------|------------------------|
| `pursuit_gain` | Eye velocity / Target velocity ratio | Drops below 0.85 (normal: 0.95-1.0) |
| `pursuit_catch_up_saccades` | Frequency of corrective saccades | Increased frequency |
| `pursuit_phase_lag` | Temporal delay behind target (ms) | Increased significantly |
| `pursuit_rms_error` | Root-mean-square position error | Elevated >2° |

**Gain Calculation:**
```
Pursuit Gain = (Eye Velocity / Target Velocity) × 100%
Impairment threshold: <85% at frequencies >0.5 Hz
```

### 4. Pupillary Light Reflex (PLR)

| Metric | Description | Intoxication Signature |
|--------|-------------|------------------------|
| `plr_latency` | Time from light onset to constriction start (ms) | Increased (>250ms vs normal 200ms) |
| `plr_constriction_velocity` | Maximum constriction speed (mm/s) | Reduced by 20-35% |
| `plr_constriction_amplitude` | Total pupil size change (mm) | Reduced amplitude |
| `plr_t75` | Time to 75% of max constriction (ms) | Prolonged |
| `plr_redilation_velocity` | Pupil recovery speed (mm/s) | Slower recovery |
| `pupil_hippus` | Spontaneous pupil oscillations | Increased irregularity |

**PLR Index:**
```
PLR_Index = (Constriction_Amplitude × Constriction_Velocity) / Latency
Lower values indicate impairment
```

### 5. Blink Dynamics

| Metric | Description | Intoxication Signature |
|--------|-------------|------------------------|
| `blink_rate` | Blinks per minute | Variable (typically increased) |
| `blink_duration` | Total blink time (ms) | Prolonged (>300ms vs normal ~250ms) |
| `blink_closure_velocity` | Lid closing speed (mm/s) | May decrease |
| `blink_opening_velocity` | Lid opening speed (mm/s) | Typically slower |
| `perclos` | % time eyes >80% closed | Elevated (>0.15) |
| `blink_interval_variability` | Coefficient of variation | Increased irregularity |

**PERCLOS Calculation:**
```
PERCLOS = (Frames with eye closure >80%) / (Total frames) × 100
Alert threshold: >15% indicates drowsiness/impairment
```

### 6. Pupil Diameter & Dynamics

| Metric | Description | Intoxication Signature |
|--------|-------------|------------------------|
| `baseline_pupil_diameter` | Resting pupil size (mm) | Context-dependent |
| `pupil_diameter_variability` | Standard deviation over time | Increased with impairment |
| `task_evoked_pupil_response` | Cognitive load pupil dilation | Blunted response |
| `pupil_asymmetry` | Left-right diameter difference (anisocoria) | May indicate neurological issue |

---

## Data Processing Pipeline

### Stage 1: Video Acquisition
```
┌─────────────────────────────────────────────────────────────────┐
│                     VIDEO ACQUISITION                           │
├─────────────────────────────────────────────────────────────────┤
│  Input: Camera Feed (IR + Visible) @ 60-120 FPS                 │
│  Output: Synchronized frame buffer with timestamps              │
│                                                                 │
│  [Camera] → [Frame Buffer] → [Timestamp Sync] → [Quality Check] │
│                                                                 │
│  Quality Metrics:                                               │
│  - Focus score (Laplacian variance)                            │
│  - Illumination uniformity                                      │
│  - Eye visibility score                                         │
└─────────────────────────────────────────────────────────────────┘
```

### Stage 2: Face & Eye Detection
```
┌─────────────────────────────────────────────────────────────────┐
│                   FACE & EYE LOCALIZATION                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  [Raw Frame] → [Face Detection] → [Eye Region ROI]              │
│                    │                    │                       │
│                    ▼                    ▼                       │
│             [MediaPipe Face]    [68-pt Landmarks]               │
│                    │                    │                       │
│                    ▼                    ▼                       │
│             [Eye Landmarks]     [Iris Center Est.]              │
│                                                                 │
│  Models:                                                        │
│  - MediaPipe Face Mesh (478 landmarks)                         │
│  - Custom eye landmark refinement network                       │
└─────────────────────────────────────────────────────────────────┘
```

### Stage 3: Iris & Pupil Segmentation
```
┌─────────────────────────────────────────────────────────────────┐
│                  IRIS/PUPIL SEGMENTATION                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  [Eye ROI] → [U-Net Segmentation] → [Contour Extraction]        │
│                     │                       │                   │
│                     ▼                       ▼                   │
│              [Pupil Mask]           [Iris Boundary]             │
│                     │                       │                   │
│                     ▼                       ▼                   │
│              [Ellipse Fit]          [Circle Fit]                │
│                     │                       │                   │
│                     └───────────┬───────────┘                   │
│                                 ▼                               │
│                    [Pupil Center, Radius, Iris Ratio]           │
│                                                                 │
│  Output: (x, y, pupil_r, iris_r, confidence)                   │
└─────────────────────────────────────────────────────────────────┘
```

### Stage 4: Gaze Estimation
```
┌─────────────────────────────────────────────────────────────────┐
│                    GAZE ESTIMATION                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  [Eye Landmarks] + [Pupil Center] + [Head Pose]                 │
│                          │                                      │
│                          ▼                                      │
│              [Gaze Vector Network]                              │
│                          │                                      │
│                          ▼                                      │
│              [3D Gaze Direction (θ, φ)]                        │
│                          │                                      │
│                          ▼                                      │
│              [Screen/World Coordinates]                         │
│                                                                 │
│  Method: Appearance-based CNN + geometric refinement            │
└─────────────────────────────────────────────────────────────────┘
```

### Stage 5: Temporal Feature Extraction
```
┌─────────────────────────────────────────────────────────────────┐
│               TEMPORAL FEATURE EXTRACTION                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  [Frame-wise Features] → [Sliding Window (2-5s)]               │
│                                    │                            │
│          ┌─────────────────────────┼─────────────────────────┐  │
│          ▼                         ▼                         ▼  │
│   [Saccade Detector]      [Blink Detector]      [Pursuit Analyzer]
│          │                         │                         │  │
│          ▼                         ▼                         ▼  │
│   - Peak velocity           - Duration              - Gain      │
│   - Latency                 - Frequency             - RMS error │
│   - Amplitude               - PERCLOS               - Phase lag │
│          │                         │                         │  │
│          └─────────────────────────┴─────────────────────────┘  │
│                                    │                            │
│                                    ▼                            │
│                    [Feature Vector: 64-128 dims]                │
│                                    │                            │
│                                    ▼                            │
│              [Temporal Sequence Buffer (30-60s)]                │
└─────────────────────────────────────────────────────────────────┘
```

### Stage 6: Classification & Decision
```
┌─────────────────────────────────────────────────────────────────┐
│                 CLASSIFICATION PIPELINE                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  [Temporal Features] → [Transformer Encoder]                    │
│                              │                                  │
│                              ▼                                  │
│                    [Multi-Head Attention]                       │
│                              │                                  │
│                              ▼                                  │
│  ┌───────────────────────────┴───────────────────────────┐     │
│  │                    OUTPUT HEADS                        │     │
│  ├────────────────┬─────────────────┬────────────────────┤     │
│  ▼                ▼                 ▼                    ▼     │
│ [Intox.       [Confidence    [Confound         [BAC           │
│  Score]        Interval]      Flags]            Estimate]      │
│  0-100         ±σ             Fatigue/Med/      Regression     │
│                               Neuro flags                       │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Model Architecture

### Recommended: Hybrid CNN-Transformer Architecture

```
                        INTOXICATION DETECTION MODEL
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│  INPUT STREAMS                                                          │
│  ─────────────                                                          │
│  [Eye ROI Video]         [Pupil Time Series]      [Gaze Coordinates]   │
│       │                         │                        │              │
│       ▼                         ▼                        ▼              │
│  ┌─────────────┐         ┌───────────────┐        ┌────────────┐       │
│  │ EfficientNet │         │ 1D Conv Block │        │ MLP Embed  │       │
│  │    B0        │         │   + LSTM      │        │            │       │
│  └──────┬──────┘         └───────┬───────┘        └─────┬──────┘       │
│         │                        │                      │               │
│         └────────────────────────┴──────────────────────┘               │
│                                  │                                      │
│                                  ▼                                      │
│                    ┌─────────────────────────┐                         │
│                    │   FEATURE FUSION LAYER   │                         │
│                    │   (Concat + Linear)      │                         │
│                    └────────────┬────────────┘                         │
│                                 │                                       │
│                                 ▼                                       │
│         ┌───────────────────────────────────────────────────┐          │
│         │            TEMPORAL TRANSFORMER ENCODER            │          │
│         │  ┌─────────────────────────────────────────────┐  │          │
│         │  │  Positional Encoding (Sinusoidal)           │  │          │
│         │  └─────────────────────────────────────────────┘  │          │
│         │                        │                          │          │
│         │  ┌─────────────────────▼─────────────────────┐   │          │
│         │  │  Multi-Head Self-Attention (8 heads)      │   │          │
│         │  │  d_model=256, d_ff=1024                   │   │          │
│         │  └─────────────────────┬─────────────────────┘   │          │
│         │                        │                          │          │
│         │  ┌─────────────────────▼─────────────────────┐   │          │
│         │  │  Feed-Forward Network + LayerNorm         │   │          │
│         │  └─────────────────────┬─────────────────────┘   │          │
│         │                        │                          │          │
│         │            (Repeat × 4 Transformer Blocks)        │          │
│         └───────────────────────┬───────────────────────────┘          │
│                                 │                                       │
│                                 ▼                                       │
│                    ┌────────────────────────┐                          │
│                    │   GLOBAL POOLING       │                          │
│                    │   (Attention Weighted) │                          │
│                    └───────────┬────────────┘                          │
│                                │                                        │
│         ┌──────────────────────┼──────────────────────┐                │
│         ▼                      ▼                      ▼                │
│  ┌─────────────┐      ┌───────────────┐      ┌───────────────┐        │
│  │ INTOXICATION │      │  CONFIDENCE   │      │   CONFOUND    │        │
│  │    HEAD     │      │     HEAD      │      │     HEAD      │        │
│  │ (Binary +   │      │ (Uncertainty  │      │ (Multi-label  │        │
│  │  Regression)│      │  Estimation)  │      │  Classifier)  │        │
│  └──────┬──────┘      └───────┬───────┘      └───────┬───────┘        │
│         │                     │                      │                 │
│         ▼                     ▼                      ▼                 │
│  [Impaired: Y/N]      [Confidence: 0-1]      [Fatigue, Med,          │
│  [BAC Est: 0.0-0.3]   [Epistemic Unc.]       Neuro Flags]            │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Model Specifications

| Component | Configuration |
|-----------|---------------|
| **Backbone (Visual)** | EfficientNet-B0, input 64×64 eye patches |
| **Temporal Encoder** | 4-layer Transformer, d_model=256, 8 heads |
| **Sequence Length** | 300-600 frames (5-10 seconds @ 60 FPS) |
| **Total Parameters** | ~12M (optimized for edge deployment) |
| **Inference Speed** | <20ms per frame on RTX 3060 |
| **Training Data** | >50,000 sessions, 500+ subjects |

### Loss Functions

```python
# Multi-task loss with uncertainty weighting
L_total = λ₁·L_classification + λ₂·L_regression + λ₃·L_confound + λ₄·L_uncertainty

Where:
- L_classification: Focal Loss (handles class imbalance)
- L_regression: Smooth L1 Loss (BAC estimation)
- L_confound: Binary Cross-Entropy (multi-label)
- L_uncertainty: Negative Log-Likelihood (calibration)
```

---

## Hardware Requirements

### Camera Specifications

| Requirement | Minimum | Recommended | Scientific-Grade |
|-------------|---------|-------------|------------------|
| **Resolution** | 720p (1280×720) | 1080p (1920×1080) | 4K (3840×2160) |
| **Frame Rate** | 30 FPS | 60 FPS | 120+ FPS |
| **Sensor Type** | CMOS | CMOS (BSI) | Global Shutter CMOS |
| **Lens** | Fixed focus | Auto-focus | Fixed prime + macro |
| **IR Capability** | None | IR illumination | Active IR + visible sync |
| **Wavelength** | Visible (400-700nm) | Near-IR (850nm) | NIR 850nm + 940nm |
| **Dynamic Range** | 8-bit | 10-bit | 12-bit HDR |
| **Interface** | USB 2.0 | USB 3.0 | GigE Vision / USB3 |

### Recommended Hardware Setup

**For Research/Clinical:**
```
Camera: FLIR Blackfly S (BFS-U3-51S5M-C)
- 5.0 MP, 75 FPS, Sony IMX250 sensor
- Global shutter (eliminates motion blur)
- GigE or USB3 interface

IR Illuminator: Custom LED array
- 850nm for pupil visibility
- 940nm for covert operation
- Synchronized strobing capability

Compute: NVIDIA Jetson AGX Orin (edge) or RTX 4080 (desktop)
```

**For Consumer/Mobile:**
```
Camera: Smartphone front camera with IR dot projector
- iPhone Pro (TrueDepth) or equivalent
- 30-60 FPS, 1080p
- Ambient IR from face unlock system

Compute: On-device Neural Engine / Snapdragon NPU
```

### Environmental Requirements

| Factor | Specification |
|--------|---------------|
| **Ambient Lighting** | 50-500 lux (office to dim) |
| **Subject Distance** | 30-60 cm from camera |
| **Head Pose Range** | ±30° yaw, ±20° pitch |
| **Pupil Visibility** | >80% of iris visible |

---

## Ethical & Accuracy Constraints

### Sources of False Positives

| Confounding Factor | Similar Symptoms | Mitigation Strategy |
|--------------------|------------------|---------------------|
| **Fatigue/Drowsiness** | Slow saccades, increased PERCLOS, reduced PLR | Time-of-day weighting, fatigue-specific classifier |
| **Medications** | Antihistamines, benzodiazepines, opioids | User disclosure prompt, medication-aware model |
| **Neurological Conditions** | MS, Parkinson's, cerebellar disorders | Baseline calibration, neurological flag output |
| **Age-Related Changes** | Presbyopia, reduced PLR amplitude | Age-normalized thresholds |
| **Contact Lenses/Glasses** | Altered pupil/iris detection | Glasses detection, confidence adjustment |
| **Caffeine/Stimulants** | Faster saccades, pupil dilation | Opposite-direction bias compensation |
| **Lighting Conditions** | Variable PLR baseline | Adaptive light normalization |
| **Eye Diseases** | Glaucoma, cataracts | Medical flag, reduced confidence |

### Accuracy Expectations

| Metric | Expected Performance |
|--------|---------------------|
| **Sensitivity (Recall)** | >92% at 0.08+ BAC |
| **Specificity** | >88% (low false positive rate) |
| **AUC-ROC** | >0.95 |
| **BAC RMSE** | ±0.015 for 0.02-0.15 range |
| **False Positive Rate** | <8% in controlled conditions |
| **Cross-Subject Generalization** | >85% accuracy on unseen subjects |

### Ethical Guidelines

1. **Informed Consent**: Users must be explicitly informed about:
   - Data collection and storage policies
   - Limitations of the technology
   - Potential consequences of results

2. **Not a Legal Standard**: This system is NOT a replacement for:
   - Blood alcohol testing (BAC breathalyzers)
   - Field sobriety tests administered by law enforcement
   - Clinical assessment by medical professionals

3. **Bias Mitigation**:
   - Training data must include diverse demographics
   - Regular bias audits across age, ethnicity, eye color
   - Transparent reporting of performance disparities

4. **Data Privacy**:
   - On-device processing preferred (no cloud video upload)
   - Biometric data encrypted at rest
   - Automatic deletion policies
   - GDPR/CCPA compliance

5. **Result Presentation**:
   - Avoid binary "impaired/not impaired" without confidence intervals
   - Display confound warnings prominently
   - Recommend professional assessment for borderline cases

### Recommended Use Cases

| Application | Appropriateness | Notes |
|-------------|-----------------|-------|
| Personal self-check | ✅ Appropriate | User's own decision-making |
| Workplace screening | ⚠️ Caution | Requires legal review, union agreements |
| Vehicle interlock | ⚠️ Caution | Secondary to breathalyzer, emergency override |
| Law enforcement | ❌ Not standalone | Supportive evidence only, not primary |
| Insurance assessment | ❌ Not recommended | Too many confounds |

---

## Implementation Roadmap

### Phase 1: Core Pipeline (Weeks 1-4)
- [ ] Video acquisition and face/eye detection
- [ ] Pupil segmentation network
- [ ] Basic gaze estimation
- [ ] Feature extraction framework

### Phase 2: Model Development (Weeks 5-10)
- [ ] Data collection protocol
- [ ] Transformer architecture implementation
- [ ] Training pipeline with multi-task loss
- [ ] Baseline model validation

### Phase 3: Refinement (Weeks 11-16)
- [ ] Confound detection heads
- [ ] Uncertainty quantification
- [ ] Edge deployment optimization
- [ ] Cross-validation across demographics

### Phase 4: Production (Weeks 17-20)
- [ ] Real-time inference optimization
- [ ] API development
- [ ] Documentation and compliance review
- [ ] Pilot deployment

---

## References

1. Komogortsev, O.V., & Karpov, A. (2013). Automated classification and scoring of smooth pursuit eye movements in the presence of fixations and saccades. *Behavior Research Methods*, 45(1), 203-215.

2. Marple-Horvat, D.E., et al. (2008). Alcohol impairs eye movements relevant for driving. *Vision Research*, 48(23), 2404-2414.

3. Whitmire, E., et al. (2021). Using Gaze and Pupil Dynamics for Alcohol Intoxication Detection. *Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies*.

4. NHTSA (2018). *The Visual Detection of DWI Motorists*. DOT HS 808 654.

---

*This document is for research and educational purposes. Implementation should involve appropriate ethical review and legal consultation.*
