"""
=============================================================================
MAIN APPLICATION - Real-Time Intoxication Detection System
Oculometric Intoxication Detection System
=============================================================================
This module provides:
- Real-time video processing pipeline
- Integration of eye tracking and ML model
- User interface with visual feedback
- Result logging and export

Author: ML Engineering Team (Computer Vision & Oculometrics)
PEP8 Compliant | Production-Ready
=============================================================================
"""

import cv2
import numpy as np
import logging
import time
import json
import argparse
import winsound
from pathlib import Path
from dataclasses import asdict
from datetime import datetime
from typing import Optional, List, Dict, Any
from collections import deque
from enum import Enum
import threading
import queue

# Local imports
from eye_tracking import (
    OculometricTracker,
    TemporalFeatureExtractor,
    EyeFrame,
    TemporalFeatures
)

try:
    import torch
    from model import (
        IntoxicationDetectionModel,
        ModelConfig,
        ModelOutput,
        IntoxicationLevel
    )
    # Also import the lightweight model for fast inference
    from train_fast import LightweightIntoxicationModel
    TORCH_AVAILABLE = True
    LIGHTWEIGHT_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    LIGHTWEIGHT_AVAILABLE = False
    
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
# CONSTANTS
# =============================================================================

class SystemState(Enum):
    """System operational states."""
    INITIALIZING = "initializing"
    CALIBRATING = "calibrating"
    READY = "ready"
    ANALYZING = "analyzing"
    RESULT = "result"
    ERROR = "error"


# Color scheme (BGR)
COLORS = {
    'green': (0, 255, 0),
    'yellow': (0, 255, 255),
    'orange': (0, 165, 255),
    'red': (0, 0, 255),
    'blue': (255, 0, 0),
    'white': (255, 255, 255),
    'black': (0, 0, 0),
    'gray': (128, 128, 128)
}

# Alert thresholds
EYE_CLOSED_THRESHOLD = 0.15  # EAR below this = eyes closed
INTOXICATION_ALERT_THRESHOLD = 0.40  # 40% probability triggers alert


# =============================================================================
# ALERT SYSTEM - SIREN SOUND
# =============================================================================

class AlertSystem:
    """
    Handles audio alerts for dangerous conditions:
    - Eyes closed (drowsiness/sleep)
    - High intoxication level
    """
    
    def __init__(self):
        self.is_alerting = False
        self.alert_thread = None
        self.stop_alert = threading.Event()
        self.last_alert_time = 0
        self.alert_cooldown = 0.5  # Minimum seconds between alerts
        self.eyes_closed_frames = 0
        self.eyes_closed_threshold_frames = 3  # Alert after 3 consecutive closed frames
        
    def play_siren(self, duration_ms: int = 500):
        """Play a loud, clear buzzer alarm sound."""
        if self.is_alerting:
            return
            
        current_time = time.time()
        if current_time - self.last_alert_time < self.alert_cooldown:
            return
            
        self.last_alert_time = current_time
        
        # Play in background thread to not block video
        def _play():
            self.is_alerting = True
            try:
                # LOUD BUZZER - continuous high-pitched alarm
                for _ in range(4):
                    if self.stop_alert.is_set():
                        break
                    # Sharp, loud buzzer tone at 2500Hz (very audible)
                    winsound.Beep(2500, 200)
                    time.sleep(0.05)  # Brief gap between beeps
            except Exception as e:
                logger.warning(f"Alert sound failed: {e}")
            finally:
                self.is_alerting = False
        
        self.alert_thread = threading.Thread(target=_play, daemon=True)
        self.alert_thread.start()
    
    def check_eyes_closed(self, ear: float) -> bool:
        """
        Check if eyes are closed and trigger alert.
        
        Args:
            ear: Eye Aspect Ratio (low = closed)
        
        Returns:
            True if alert was triggered
        """
        if ear < EYE_CLOSED_THRESHOLD:
            self.eyes_closed_frames += 1
            if self.eyes_closed_frames >= self.eyes_closed_threshold_frames:
                logger.warning(f"⚠️ EYES CLOSED DETECTED! EAR={ear:.2f}")
                self.play_siren()
                return True
        else:
            self.eyes_closed_frames = 0
        return False
    
    def check_intoxication(self, probability: float) -> bool:
        """
        Check if intoxication level is high and trigger alert.
        
        Args:
            probability: Intoxication probability (0-1)
        
        Returns:
            True if alert was triggered
        """
        if probability > INTOXICATION_ALERT_THRESHOLD:
            logger.warning(f"⚠️ HIGH INTOXICATION DETECTED! Prob={probability:.1%}")
            self.play_siren()
            return True
        return False
    
    def stop(self):
        """Stop any ongoing alerts."""
        self.stop_alert.set()
        if self.alert_thread and self.alert_thread.is_alive():
            self.alert_thread.join(timeout=1.0)


# =============================================================================
# VISUALIZATION HELPER
# =============================================================================

class Visualizer:
    """
    Handles all visual feedback and UI rendering.
    """
    
    def __init__(self, frame_width: int = 1280, frame_height: int = 720):
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # History for graphs
        self.ear_history = deque(maxlen=100)
        self.gaze_history = deque(maxlen=100)
        self.pupil_history = deque(maxlen=100)
        
        # Fonts
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.font_thickness = 2
    
    def draw_eye_tracking(
        self,
        frame: np.ndarray,
        eye_frame: EyeFrame
    ) -> np.ndarray:
        """Draw eye tracking visualization on frame."""
        if not eye_frame.face_detected:
            cv2.putText(frame, "No face detected", (10, 30),
                       self.font, 0.8, COLORS['red'], 2)
            return frame
        
        # Draw eye landmarks if available
        if eye_frame.landmarks is not None:
            self._draw_eye_landmarks(frame, eye_frame.landmarks)
        
        # Draw pupil centers
        if eye_frame.left_pupil:
            cx = int(eye_frame.left_pupil.center_x * self.frame_width)
            cy = int(eye_frame.left_pupil.center_y * self.frame_height)
            r = int(eye_frame.left_pupil.diameter_px / 2)
            cv2.circle(frame, (cx, cy), r, COLORS['green'], 2)
            cv2.circle(frame, (cx, cy), 3, COLORS['blue'], -1)
        
        if eye_frame.right_pupil:
            cx = int(eye_frame.right_pupil.center_x * self.frame_width)
            cy = int(eye_frame.right_pupil.center_y * self.frame_height)
            r = int(eye_frame.right_pupil.diameter_px / 2)
            cv2.circle(frame, (cx, cy), r, COLORS['green'], 2)
            cv2.circle(frame, (cx, cy), 3, COLORS['blue'], -1)
        
        # Draw gaze direction
        if eye_frame.gaze:
            self._draw_gaze_indicator(frame, eye_frame.gaze)
        
        # Draw eye openness bar
        if eye_frame.eye_openness:
            self._draw_ear_bar(frame, eye_frame.eye_openness.avg_ear)
            self.ear_history.append(eye_frame.eye_openness.avg_ear)
        
        # Update histories
        if eye_frame.gaze:
            self.gaze_history.append((eye_frame.gaze.yaw, eye_frame.gaze.pitch))
        if eye_frame.left_pupil and eye_frame.right_pupil:
            avg_pupil = (eye_frame.left_pupil.diameter_mm + 
                        eye_frame.right_pupil.diameter_mm) / 2
            self.pupil_history.append(avg_pupil)
        
        return frame
    
    def _draw_eye_landmarks(self, frame: np.ndarray, landmarks: np.ndarray):
        """Draw MediaPipe eye landmarks."""
        # Draw left eye contour
        left_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263]
        right_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133]
        
        for indices, color in [(left_eye_indices, COLORS['green']),
                               (right_eye_indices, COLORS['green'])]:
            points = landmarks[indices, :2].astype(int)
            for i in range(len(points)):
                cv2.line(frame, tuple(points[i]), 
                        tuple(points[(i+1) % len(points)]), color, 1)
    
    def _draw_gaze_indicator(self, frame: np.ndarray, gaze):
        """Draw gaze direction indicator."""
        center_x = self.frame_width - 100
        center_y = 100
        
        # Draw background circle
        cv2.circle(frame, (center_x, center_y), 60, COLORS['gray'], 2)
        cv2.circle(frame, (center_x, center_y), 3, COLORS['white'], -1)
        
        # Draw gaze point
        gaze_x = int(center_x + gaze.yaw * 1.5)
        gaze_y = int(center_y + gaze.pitch * 1.5)
        cv2.circle(frame, (gaze_x, gaze_y), 8, COLORS['blue'], -1)
        cv2.line(frame, (center_x, center_y), (gaze_x, gaze_y), COLORS['blue'], 2)
        
        # Label
        cv2.putText(frame, f"Gaze: ({gaze.yaw:.1f}, {gaze.pitch:.1f})",
                   (center_x - 50, center_y + 80),
                   self.font, 0.4, COLORS['white'], 1)
    
    def _draw_ear_bar(self, frame: np.ndarray, ear: float):
        """Draw Eye Aspect Ratio bar."""
        x, y = 10, self.frame_height - 120
        width, height = 200, 20
        
        # Background
        cv2.rectangle(frame, (x, y), (x + width, y + height), COLORS['gray'], -1)
        
        # EAR fill
        fill_width = int(min(ear / 0.4, 1.0) * width)
        color = COLORS['green'] if ear > 0.25 else (COLORS['yellow'] if ear > 0.15 else COLORS['red'])
        cv2.rectangle(frame, (x, y), (x + fill_width, y + height), color, -1)
        
        # Border
        cv2.rectangle(frame, (x, y), (x + width, y + height), COLORS['white'], 2)
        
        # Label
        cv2.putText(frame, f"Eye Openness: {ear:.2f}",
                   (x, y - 5), self.font, 0.5, COLORS['white'], 1)
    
    def draw_temporal_features(
        self,
        frame: np.ndarray,
        features: TemporalFeatures
    ) -> np.ndarray:
        """Draw temporal feature summary."""
        x, y = 10, 50
        line_height = 25
        
        metrics = [
            f"HGN: {'DETECTED' if features.hgn_detected else 'None'} "
            f"(score: {features.hgn_score:.2f})",
            f"Saccades: {features.saccade_count} "
            f"(vel: {features.saccade_avg_velocity:.1f} deg/s)",
            f"Pursuit Gain: {features.pursuit_gain:.2f}",
            f"Blink Rate: {features.blink_rate_per_min:.1f}/min",
            f"PERCLOS: {features.perclos:.1%}",
            f"Pupil: {features.pupil_diameter_mean:.2f}mm "
            f"(±{features.pupil_diameter_std:.2f})"
        ]
        
        for i, text in enumerate(metrics):
            cv2.putText(frame, text, (x, y + i * line_height),
                       self.font, 0.5, COLORS['white'], 1)
        
        return frame
    
    def draw_result(
        self,
        frame: np.ndarray,
        result: Optional['ModelOutput'],
        state: SystemState,
        is_demo_mode: bool = True
    ) -> np.ndarray:
        """Draw detection result."""
        # Status bar at top
        status_text = f"Status: {state.value.upper()}"
        cv2.rectangle(frame, (0, 0), (self.frame_width, 30), COLORS['black'], -1)
        cv2.putText(frame, status_text, (10, 22),
                   self.font, 0.6, COLORS['white'], 2)
        
        # DEMO MODE warning banner
        if is_demo_mode:
            banner_text = "** DEMO MODE - UNTRAINED MODEL - RESULTS ARE RANDOM **"
            cv2.rectangle(frame, (0, 30), (self.frame_width, 55), (0, 0, 180), -1)
            text_size = cv2.getTextSize(banner_text, self.font, 0.5, 1)[0]
            text_x = (self.frame_width - text_size[0]) // 2
            cv2.putText(frame, banner_text, (text_x, 47),
                       self.font, 0.5, COLORS['white'], 1)
        
        if result is None or state != SystemState.RESULT:
            return frame
        
        # Result panel on the right
        panel_x = self.frame_width - 350
        panel_width = 340
        panel_height = 300
        
        # Panel background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, 60), 
                     (panel_x + panel_width, 60 + panel_height),
                     COLORS['black'], -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Demo mode indicator in panel
        if is_demo_mode:
            cv2.putText(frame, "[DEMO - Random Output]", (panel_x + 60, 85),
                       self.font, 0.5, COLORS['yellow'], 1)
        
        # Title
        title_color = COLORS['red'] if result.is_impaired else COLORS['green']
        title = "IMPAIRMENT DETECTED" if result.is_impaired else "NO IMPAIRMENT"
        cv2.putText(frame, title, (panel_x + 20, 110),
                   self.font, 0.8, title_color, 2)
        
        # Probability bar
        y = 135
        bar_width = 280
        prob_fill = int(result.impairment_probability * bar_width)
        cv2.rectangle(frame, (panel_x + 30, y), 
                     (panel_x + 30 + bar_width, y + 25), COLORS['gray'], -1)
        cv2.rectangle(frame, (panel_x + 30, y),
                     (panel_x + 30 + prob_fill, y + 25), title_color, -1)
        cv2.putText(frame, f"Probability: {result.impairment_probability:.1%}",
                   (panel_x + 30, y - 5), self.font, 0.5, COLORS['white'], 1)
        
        # Metrics
        y = 150
        lines = [
            f"Level: {result.impairment_level.name}",
            f"Est. BAC: {result.estimated_bac:.3f}",
            f"BAC Range: [{result.bac_confidence_interval[0]:.3f}, "
            f"{result.bac_confidence_interval[1]:.3f}]",
            f"Confidence: {result.total_confidence:.1%}",
            f"",
            "Confound Flags:"
        ]
        
        for line in lines:
            cv2.putText(frame, line, (panel_x + 30, y),
                       self.font, 0.5, COLORS['white'], 1)
            y += 22
        
        # Confound flags
        for name, prob in result.confound_flags.items():
            flag_color = COLORS['yellow'] if prob > 0.5 else COLORS['gray']
            text = f"  {name}: {prob:.0%}"
            cv2.putText(frame, text, (panel_x + 30, y),
                       self.font, 0.4, flag_color, 1)
            y += 18
        
        return frame
    
    def draw_graphs(self, frame: np.ndarray) -> np.ndarray:
        """Draw time-series graphs."""
        # EAR history graph
        if len(self.ear_history) > 10:
            self._draw_graph(
                frame, list(self.ear_history),
                x=10, y=self.frame_height - 80,
                width=200, height=50,
                min_val=0, max_val=0.5,
                color=COLORS['green'],
                label="EAR"
            )
        
        return frame
    
    def _draw_graph(
        self,
        frame: np.ndarray,
        data: List[float],
        x: int, y: int,
        width: int, height: int,
        min_val: float, max_val: float,
        color: tuple,
        label: str
    ):
        """Draw a simple line graph."""
        # Background
        cv2.rectangle(frame, (x, y), (x + width, y + height), COLORS['black'], -1)
        cv2.rectangle(frame, (x, y), (x + width, y + height), COLORS['gray'], 1)
        
        if len(data) < 2:
            return
        
        # Draw line
        points = []
        for i, val in enumerate(data):
            px = x + int(i * width / len(data))
            py = y + height - int((val - min_val) / (max_val - min_val) * height)
            py = max(y, min(y + height, py))
            points.append((px, py))
        
        for i in range(len(points) - 1):
            cv2.line(frame, points[i], points[i + 1], color, 1)


# =============================================================================
# INFERENCE PIPELINE
# =============================================================================

class InferencePipeline:
    """
    Manages the complete inference pipeline including:
    - Model loading and management
    - Feature accumulation
    - Prediction timing
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "auto",
        analysis_window_s: float = 5.0,
        use_lightweight: bool = True
    ):
        """
        Initialize inference pipeline.
        
        Args:
            model_path: Path to trained model weights (optional)
            device: "cuda", "cpu", or "auto"
            analysis_window_s: Duration of analysis window in seconds
            use_lightweight: Whether to use the lightweight LSTM model
        """
        self.analysis_window_s = analysis_window_s
        self.model = None
        self.device = None
        self.use_lightweight = use_lightweight
        self.is_trained = False
        
        if TORCH_AVAILABLE:
            # Determine device
            if device == "auto":
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)
            
            # Check for trained lightweight model first
            # Use absolute path based on this script's location
            script_dir = Path(__file__).parent.resolve()
            lightweight_path = script_dir / "checkpoints" / "best_model.pth"
            
            if use_lightweight and LIGHTWEIGHT_AVAILABLE and lightweight_path.exists():
                # Use trained lightweight model
                self.model = LightweightIntoxicationModel(hidden_dim=64, num_layers=2)
                checkpoint = torch.load(lightweight_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.is_trained = True
                logger.info(f"Loaded TRAINED lightweight model (Val Acc: {checkpoint.get('val_acc', 'N/A'):.1%})")
            elif model_path and Path(model_path).exists():
                # Use provided model path
                config = ModelConfig()
                self.model = IntoxicationDetectionModel(config)
                state_dict = torch.load(model_path, map_location=self.device)
                if 'model_state_dict' in state_dict:
                    self.model.load_state_dict(state_dict['model_state_dict'])
                else:
                    self.model.load_state_dict(state_dict)
                self.is_trained = True
                logger.info(f"Loaded model weights from {model_path}")
            else:
                # Fallback to untrained model
                config = ModelConfig()
                self.model = IntoxicationDetectionModel(config)
                logger.warning("No trained model found. Using random initialization (DEMO MODE).")
            
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"Model loaded on {self.device}")
        else:
            logger.warning("PyTorch not available. Model inference disabled.")
        
        # Feature buffers
        self.temporal_buffer: List[TemporalFeatures] = []
        self.gaze_buffer: List[tuple] = []
        self.pupil_buffer: List[tuple] = []
        
        # Timing
        self.last_prediction_time = 0
        self.prediction_interval_s = 2.0  # Predict every 2 seconds
    
    def add_features(
        self,
        temporal_features: Optional[TemporalFeatures],
        eye_frame: Optional[EyeFrame]
    ):
        """Add new features to buffers."""
        if temporal_features:
            self.temporal_buffer.append(temporal_features)
            # Keep only recent features
            max_features = int(self.analysis_window_s * 2)  # ~2 features per second
            if len(self.temporal_buffer) > max_features:
                self.temporal_buffer = self.temporal_buffer[-max_features:]
        
        if eye_frame and eye_frame.gaze:
            self.gaze_buffer.append((
                eye_frame.gaze.yaw,
                eye_frame.gaze.pitch,
                eye_frame.gaze.point_of_regard_x,
                eye_frame.gaze.point_of_regard_y
            ))
            
            # Keep only recent gaze data
            max_gaze = int(self.analysis_window_s * 60)  # ~60 FPS
            if len(self.gaze_buffer) > max_gaze:
                self.gaze_buffer = self.gaze_buffer[-max_gaze:]
        
        if eye_frame and eye_frame.left_pupil and eye_frame.right_pupil:
            self.pupil_buffer.append((
                eye_frame.left_pupil.diameter_mm,
                eye_frame.right_pupil.diameter_mm,
                eye_frame.left_pupil.confidence,
                eye_frame.right_pupil.confidence
            ))
            
            if len(self.pupil_buffer) > max_gaze:
                self.pupil_buffer = self.pupil_buffer[-max_gaze:]
    
    def should_predict(self) -> bool:
        """Check if we should run prediction."""
        if self.model is None:
            return False
        
        current_time = time.time()
        if current_time - self.last_prediction_time < self.prediction_interval_s:
            return False
        
        # Need minimum data
        if len(self.temporal_buffer) < 2:
            return False
        
        return True
    
    def predict(self) -> Optional[ModelOutput]:
        """Run model prediction on accumulated features."""
        if not self.should_predict():
            return None
        
        self.last_prediction_time = time.time()
        
        try:
            # Use shorter sequences for lightweight model
            target_len = 60 if self.use_lightweight else 300
            
            # Prepare temporal features - expand to match sequence length
            if self.temporal_buffer:
                feature_vecs = [f.feature_vector for f in self.temporal_buffer]
                temporal_array = np.array(feature_vecs)  # shape: (n_features, 64)
                
                # Interpolate temporal features to match target_len
                n_temporal = len(temporal_array)
                indices = np.linspace(0, n_temporal - 1, target_len).astype(int)
                temporal_array = temporal_array[indices]  # shape: (target_len, 64)
                
                temporal_tensor = torch.tensor(
                    temporal_array, dtype=torch.float32
                ).unsqueeze(0).to(self.device)
            else:
                return None
            
            # Prepare gaze sequence - pad/truncate to target_len
            if self.gaze_buffer:
                gaze_array = np.array(self.gaze_buffer[-target_len:])
                if len(gaze_array) < target_len:
                    gaze_array = np.pad(
                        gaze_array, 
                        ((target_len - len(gaze_array), 0), (0, 0)),
                        mode='edge'
                    )
                gaze_tensor = torch.tensor(
                    gaze_array, dtype=torch.float32
                ).unsqueeze(0).to(self.device)
            else:
                # Create dummy gaze tensor for lightweight model
                gaze_tensor = torch.zeros(1, target_len, 4, device=self.device)
            
            # Prepare pupil sequence - pad/truncate to target_len
            if self.pupil_buffer:
                pupil_array = np.array(self.pupil_buffer[-target_len:])
                if len(pupil_array) < target_len:
                    pupil_array = np.pad(
                        pupil_array,
                        ((target_len - len(pupil_array), 0), (0, 0)),
                        mode='edge'
                    )
                pupil_tensor = torch.tensor(
                    pupil_array, dtype=torch.float32
                ).unsqueeze(0).to(self.device)
            else:
                # Create dummy pupil tensor for lightweight model
                pupil_tensor = torch.zeros(1, target_len, 4, device=self.device)
            
            # Run prediction based on model type
            if self.use_lightweight and hasattr(self.model, 'binary_head'):
                # Lightweight model - direct forward pass
                with torch.no_grad():
                    outputs = self.model(
                        temporal_features=temporal_tensor,
                        gaze_sequence=gaze_tensor,
                        pupil_sequence=pupil_tensor
                    )
                
                # Convert to ModelOutput
                import torch.nn.functional as F
                
                binary_prob = torch.sigmoid(outputs['binary_logits']).item()
                level_probs = F.softmax(outputs['level_logits'], dim=-1)[0]
                level_idx = level_probs.argmax().item()
                bac_mean = outputs['bac_mean'][0, 0].item()
                
                # Confounds
                confound_probs = torch.sigmoid(outputs['confound_logits'])[0]
                confound_names = ['fatigue', 'medication', 'neurological', 'age_related', 'environmental']
                confound_flags = {name: prob.item() for name, prob in zip(confound_names, confound_probs)}
                
                # Uncertainty
                epistemic = outputs['epistemic_uncertainty'][0, 0].item()
                aleatoric = outputs['aleatoric_uncertainty'][0, 0].item()
                
                result = ModelOutput(
                    is_impaired=binary_prob > 0.5,
                    impairment_probability=binary_prob,
                    impairment_level=IntoxicationLevel(level_idx),
                    estimated_bac=bac_mean,
                    bac_confidence_interval=(max(0, bac_mean - 0.02), min(0.4, bac_mean + 0.02)),
                    epistemic_uncertainty=epistemic,
                    aleatoric_uncertainty=aleatoric,
                    total_confidence=1.0 - (epistemic + aleatoric) / 2,
                    confound_flags=confound_flags
                )
            else:
                # Full model - use predict method
                result = self.model.predict(
                    temporal_features=temporal_tensor,
                    gaze_sequence=gaze_tensor,
                    pupil_sequence=pupil_tensor
                )
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return None


# =============================================================================
# MAIN APPLICATION
# =============================================================================

class IntoxicationDetectorApp:
    """
    Main application class for the Intoxication Detection System.
    """
    
    def __init__(
        self,
        camera_id: int = 0,
        model_path: Optional[str] = None,
        display: bool = True,
        log_results: bool = True,
        output_dir: str = "results"
    ):
        """
        Initialize the application.
        
        Args:
            camera_id: Camera device ID
            model_path: Path to trained model weights
            display: Whether to show visualization
            log_results: Whether to log results to file
            output_dir: Directory for output files
        """
        self.camera_id = camera_id
        self.display = display
        self.log_results = log_results
        self.output_dir = Path(output_dir)
        
        # Create output directory
        if log_results:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.tracker = OculometricTracker()
        self.feature_extractor = TemporalFeatureExtractor(
            window_duration_s=5.0,
            sample_rate_hz=60.0
        )
        self.pipeline = InferencePipeline(model_path=model_path, use_lightweight=True)
        self.visualizer = Visualizer()
        self.alert_system = AlertSystem()  # Siren alert system
        
        # Demo mode flag - True if no trained model loaded
        self.demo_mode = not self.pipeline.is_trained
        
        # State
        self.state = SystemState.INITIALIZING
        self.running = False
        self.latest_result: Optional[ModelOutput] = None
        
        # Results logging
        self.results_log: List[Dict] = []
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        logger.info("IntoxicationDetectorApp initialized")
    
    def run(self):
        """Run the main application loop."""
        # Open camera
        cap = cv2.VideoCapture(self.camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
        
        if not cap.isOpened():
            logger.error(f"Failed to open camera {self.camera_id}")
            return
        
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        
        logger.info(f"Camera opened: {actual_width}x{actual_height} @ {actual_fps} FPS")
        
        self.visualizer.frame_width = actual_width
        self.visualizer.frame_height = actual_height
        
        self.running = True
        self.state = SystemState.ANALYZING
        
        frame_count = 0
        start_time = time.time()
        fps_update_time = start_time
        current_fps = 0
        
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Failed to read frame")
                    continue
                
                frame_count += 1
                current_time = time.time()
                
                # Process frame
                eye_frame = self.tracker.process_frame(frame, current_time)
                
                # Extract temporal features
                temporal_features = self.feature_extractor.add_frame(eye_frame)
                
                # Add to inference pipeline
                self.pipeline.add_features(temporal_features, eye_frame)
                
                # Run prediction
                result = self.pipeline.predict()
                if result:
                    self.latest_result = result
                    self.state = SystemState.RESULT
                    
                    # Log result
                    if self.log_results:
                        self._log_result(result, temporal_features)
                    
                    # 🚨 ALERT: Check intoxication level (>40%)
                    self.alert_system.check_intoxication(result.impairment_probability)
                
                # 🚨 ALERT: Check if eyes are closed
                if eye_frame and eye_frame.eye_openness is not None:
                    eyes_closed = self.alert_system.check_eyes_closed(eye_frame.eye_openness.avg_ear)
                    if eyes_closed:
                        # Draw warning on frame
                        cv2.putText(frame, "!! EYES CLOSED - WAKE UP !!", 
                                   (actual_width // 2 - 200, 100),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                
                # Calculate FPS
                if current_time - fps_update_time >= 1.0:
                    current_fps = frame_count / (current_time - start_time)
                    fps_update_time = current_time
                
                # Display
                if self.display:
                    display_frame = frame.copy()
                    
                    # Draw eye tracking
                    display_frame = self.visualizer.draw_eye_tracking(
                        display_frame, eye_frame
                    )
                    
                    # Draw temporal features
                    if temporal_features:
                        display_frame = self.visualizer.draw_temporal_features(
                            display_frame, temporal_features
                        )
                    
                    # Draw result
                    display_frame = self.visualizer.draw_result(
                        display_frame, self.latest_result, self.state,
                        is_demo_mode=self.demo_mode
                    )
                    
                    # Draw graphs
                    display_frame = self.visualizer.draw_graphs(display_frame)
                    
                    # FPS counter
                    cv2.putText(display_frame, f"FPS: {current_fps:.1f}",
                               (actual_width - 120, 22),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['white'], 2)
                    
                    cv2.imshow("Intoxication Detector", display_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        self.running = False
                    elif key == ord('r'):
                        # Reset
                        self.latest_result = None
                        self.state = SystemState.ANALYZING
                    elif key == ord('s'):
                        # Save screenshot
                        self._save_screenshot(display_frame)
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.tracker.close()
            self.alert_system.stop()  # Stop any ongoing alerts
            
            # Save results log
            if self.log_results and self.results_log:
                self._save_results_log()
            
            # Print session conclusion
            self._print_conclusion()
            
            logger.info("Application closed")
    
    def _print_conclusion(self):
        """Print session summary and conclusion."""
        print("\n")
        print("╔" + "═" * 70 + "╗")
        print("║" + " " * 20 + "SESSION CONCLUSION" + " " * 32 + "║")
        print("╚" + "═" * 70 + "╝")
        print()
        
        if not self.results_log:
            print("  ⚠ No predictions were made during this session.")
            print("    (Need ~5 seconds of tracking data for first prediction)")
        else:
            # Calculate summary statistics
            total_predictions = len(self.results_log)
            impaired_count = sum(1 for r in self.results_log if r['is_impaired'])
            avg_probability = sum(r['impairment_probability'] for r in self.results_log) / total_predictions
            avg_bac = sum(r['estimated_bac'] for r in self.results_log) / total_predictions
            avg_confidence = sum(r['total_confidence'] for r in self.results_log) / total_predictions
            
            print(f"  📊 SESSION STATISTICS:")
            print(f"  ─────────────────────────────────────────────────")
            print(f"  │ Total Predictions:     {total_predictions}")
            print(f"  │ Impairment Detected:   {impaired_count}/{total_predictions} ({impaired_count/total_predictions*100:.1f}%)")
            print(f"  │ Avg Impairment Prob:   {avg_probability:.1%}")
            print(f"  │ Avg Estimated BAC:     {avg_bac:.4f}")
            print(f"  │ Avg Model Confidence:  {avg_confidence:.1%}")
            print(f"  ─────────────────────────────────────────────────")
            
            # Get last result for current state
            last = self.results_log[-1]
            print()
            print(f"  🔬 FINAL ASSESSMENT:")
            print(f"  ─────────────────────────────────────────────────")
            if last['is_impaired']:
                print(f"  │ Status:    ⚠️  IMPAIRMENT INDICATORS DETECTED")
            else:
                print(f"  │ Status:    ✅ NO IMPAIRMENT DETECTED")
            print(f"  │ Level:     {last['impairment_level']}")
            print(f"  │ BAC Est:   {last['estimated_bac']:.4f} [{last['bac_ci_lower']:.4f} - {last['bac_ci_upper']:.4f}]")
            print(f"  │ Confidence: {last['total_confidence']:.1%}")
            print(f"  ─────────────────────────────────────────────────")
            
            # Confounds
            confounds_detected = [k for k, v in last['confound_flags'].items() if v > 0.5]
            if confounds_detected:
                print()
                print(f"  ⚡ CONFOUNDING FACTORS DETECTED:")
                for c in confounds_detected:
                    print(f"     • {c.replace('_', ' ').title()}: {last['confound_flags'][c]:.0%}")
        
        print()
        print("  ⚠️  IMPORTANT NOTICE:")
        print("  ─────────────────────────────────────────────────")
        print("  │ This is a RESEARCH PROTOTYPE with untrained weights.")
        print("  │ Results are NOT clinically or legally valid.")
        print("  │ Do NOT make safety decisions based on this output.")
        print("  ─────────────────────────────────────────────────")
        print()
        
        if self.results_log:
            output_file = self.output_dir / f"results_{self.session_id}.json"
            print(f"  📁 Results saved to: {output_file}")
        
        print()
        print("  Thank you for testing the Oculometric Intoxication Detection System!")
        print()

    def _log_result(
        self,
        result: ModelOutput,
        features: Optional[TemporalFeatures]
    ):
        """Log a detection result."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'is_impaired': result.is_impaired,
            'impairment_probability': result.impairment_probability,
            'impairment_level': result.impairment_level.name,
            'estimated_bac': result.estimated_bac,
            'bac_ci_lower': result.bac_confidence_interval[0],
            'bac_ci_upper': result.bac_confidence_interval[1],
            'total_confidence': result.total_confidence,
            'epistemic_uncertainty': result.epistemic_uncertainty,
            'aleatoric_uncertainty': result.aleatoric_uncertainty,
            'confound_flags': result.confound_flags
        }
        
        if features:
            entry.update({
                'hgn_detected': features.hgn_detected,
                'hgn_score': features.hgn_score,
                'saccade_count': features.saccade_count,
                'saccade_avg_velocity': features.saccade_avg_velocity,
                'pursuit_gain': features.pursuit_gain,
                'blink_rate': features.blink_rate_per_min,
                'perclos': features.perclos,
                'pupil_mean': features.pupil_diameter_mean,
                'pupil_std': features.pupil_diameter_std
            })
        
        self.results_log.append(entry)
    
    def _save_results_log(self):
        """Save results log to JSON file."""
        filename = self.output_dir / f"results_{self.session_id}.json"
        with open(filename, 'w') as f:
            json.dump(self.results_log, f, indent=2)
        logger.info(f"Results saved to {filename}")
    
    def _save_screenshot(self, frame: np.ndarray):
        """Save a screenshot."""
        filename = self.output_dir / f"screenshot_{datetime.now().strftime('%H%M%S')}.jpg"
        cv2.imwrite(str(filename), frame)
        logger.info(f"Screenshot saved to {filename}")


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Oculometric Intoxication Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                         # Run with default webcam
  python main.py --camera 1              # Use camera ID 1
  python main.py --model weights.pth     # Load trained model
  python main.py --no-display            # Run without visualization
  python main.py --output-dir ./logs     # Custom output directory

Controls:
  q - Quit
  r - Reset analysis
  s - Save screenshot
        """
    )
    
    parser.add_argument(
        '--camera', type=int, default=0,
        help='Camera device ID (default: 0)'
    )
    parser.add_argument(
        '--model', type=str, default=None,
        help='Path to trained model weights (.pth file)'
    )
    parser.add_argument(
        '--no-display', action='store_true',
        help='Run without visualization'
    )
    parser.add_argument(
        '--no-logging', action='store_true',
        help='Disable result logging'
    )
    parser.add_argument(
        '--output-dir', type=str, default='results',
        help='Output directory for logs and screenshots'
    )
    
    args = parser.parse_args()
    
    print("""
╔═══════════════════════════════════════════════════════════════════╗
║         OCULOMETRIC INTOXICATION DETECTION SYSTEM                 ║
║                    Research / Educational Use                     ║
╚═══════════════════════════════════════════════════════════════════╝

DISCLAIMER: This system is for research purposes only.
It is NOT a substitute for professional medical or legal assessment.
Results should NOT be used for legal, employment, or safety-critical decisions.

Press ENTER to continue...
    """)
    input()
    
    # Run application
    app = IntoxicationDetectorApp(
        camera_id=args.camera,
        model_path=args.model,
        display=not args.no_display,
        log_results=not args.no_logging,
        output_dir=args.output_dir
    )
    
    app.run()


if __name__ == "__main__":
    main()
