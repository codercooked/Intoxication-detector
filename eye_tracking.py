"""
=============================================================================
EYE TRACKING & FEATURE EXTRACTION MODULE
Oculometric Intoxication Detection System
=============================================================================
This module handles:
- Face and eye landmark detection using MediaPipe
- Pupil and iris segmentation
- Gaze estimation
- Eye movement feature extraction (saccades, smooth pursuit, blinks)

Author: ML Engineering Team (Computer Vision & Oculometrics)
PEP8 Compliant | Highly Documented
=============================================================================
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any
from collections import deque
from enum import Enum
import time

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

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
# DATA CLASSES FOR STRUCTURED OUTPUT
# =============================================================================

@dataclass
class PupilMeasurement:
    """Single frame pupil measurement."""
    center_x: float  # Normalized [0,1]
    center_y: float  # Normalized [0,1]
    diameter_px: float  # Pixels
    diameter_mm: float  # Estimated millimeters
    confidence: float  # Detection confidence [0,1]
    timestamp: float  # Unix timestamp


@dataclass
class GazeVector:
    """3D gaze direction estimate."""
    yaw: float  # Horizontal angle (degrees)
    pitch: float  # Vertical angle (degrees)
    point_of_regard_x: float  # Screen/world x coordinate
    point_of_regard_y: float  # Screen/world y coordinate
    confidence: float


@dataclass
class BlinkEvent:
    """Detected blink event."""
    start_time: float
    end_time: float
    duration_ms: float
    closure_velocity: float  # Lid closing speed
    opening_velocity: float  # Lid opening speed
    amplitude: float  # Maximum closure percentage


@dataclass
class SaccadeEvent:
    """Detected saccade (rapid eye movement)."""
    start_time: float
    end_time: float
    duration_ms: float
    amplitude_deg: float  # Angular displacement
    peak_velocity_deg_s: float  # Maximum velocity
    direction_deg: float  # Movement direction (0=right, 90=up)
    latency_ms: float  # Time from stimulus (if applicable)
    accuracy: float  # Hit accuracy (1.0 = perfect)


@dataclass
class SmoothPursuitMetrics:
    """Metrics for smooth pursuit eye movements."""
    gain: float  # Eye velocity / Target velocity
    phase_lag_ms: float  # Temporal delay
    rms_error_deg: float  # Position error
    catch_up_saccade_count: int  # Corrective saccades
    target_frequency_hz: float


@dataclass
class EyeOpenness:
    """Eye aperture measurement for blink detection."""
    left_ear: float  # Eye Aspect Ratio (left)
    right_ear: float  # Eye Aspect Ratio (right)
    avg_ear: float
    perclos: float  # Percentage of eye closure
    is_blink: bool


@dataclass
class EyeFrame:
    """Complete eye data for a single frame."""
    timestamp: float
    frame_number: int
    
    # Pupil measurements
    left_pupil: Optional[PupilMeasurement] = None
    right_pupil: Optional[PupilMeasurement] = None
    
    # Gaze
    gaze: Optional[GazeVector] = None
    
    # Eye openness
    eye_openness: Optional[EyeOpenness] = None
    
    # Raw landmarks for debugging
    landmarks: Optional[np.ndarray] = None
    
    # Quality metrics
    quality_score: float = 0.0
    face_detected: bool = False


@dataclass
class TemporalFeatures:
    """
    Aggregated temporal features over a time window.
    These are the primary inputs to the intoxication classifier.
    """
    window_duration_s: float
    timestamp: float
    
    # HGN (Horizontal Gaze Nystagmus)
    hgn_detected: bool = False
    hgn_onset_angle: float = 0.0
    hgn_amplitude: float = 0.0
    hgn_frequency: float = 0.0
    hgn_score: float = 0.0  # Composite 0-1
    
    # Saccade metrics
    saccade_count: int = 0
    saccade_avg_velocity: float = 0.0
    saccade_avg_latency: float = 0.0
    saccade_avg_accuracy: float = 0.0
    anti_saccade_error_rate: float = 0.0
    
    # Smooth pursuit metrics
    pursuit_gain: float = 0.0
    pursuit_phase_lag: float = 0.0
    pursuit_rms_error: float = 0.0
    pursuit_catch_up_count: int = 0
    
    # PLR (Pupillary Light Reflex) - requires flash stimulus
    plr_latency_ms: float = 0.0
    plr_constriction_velocity: float = 0.0
    plr_constriction_amplitude: float = 0.0
    plr_t75_ms: float = 0.0
    plr_index: float = 0.0
    
    # Blink metrics
    blink_count: int = 0
    blink_rate_per_min: float = 0.0
    blink_avg_duration_ms: float = 0.0
    perclos: float = 0.0
    blink_interval_cv: float = 0.0  # Coefficient of variation
    
    # Pupil dynamics
    pupil_diameter_mean: float = 0.0
    pupil_diameter_std: float = 0.0
    pupil_asymmetry: float = 0.0
    
    # Raw feature vector for ML model
    feature_vector: np.ndarray = field(default_factory=lambda: np.zeros(64))


# =============================================================================
# MEDIAPIPE FACE MESH INDICES FOR EYES
# =============================================================================

# Left eye contour landmarks
LEFT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
# Right eye contour landmarks  
RIGHT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# Iris landmarks (MediaPipe Face Mesh with iris)
LEFT_IRIS_INDICES = [474, 475, 476, 477]  # Left iris landmarks
RIGHT_IRIS_INDICES = [469, 470, 471, 472]  # Right iris landmarks

# Eye corner landmarks for EAR calculation
LEFT_EYE_EAR_INDICES = [362, 385, 387, 263, 373, 380]  # P1-P6 for EAR
RIGHT_EYE_EAR_INDICES = [33, 160, 158, 133, 153, 144]  # P1-P6 for EAR


# =============================================================================
# EYE TRACKER CLASS
# =============================================================================

class OculometricTracker:
    """
    Real-time eye tracking and feature extraction.
    
    Uses MediaPipe Face Mesh for landmark detection and computes:
    - Pupil center and diameter
    - Gaze direction
    - Eye openness (for blink detection)
    - Frame-by-frame quality metrics
    """
    
    # Default camera calibration (will be overridden by actual calibration)
    DEFAULT_FOCAL_LENGTH_PX = 640  # Approximate for 720p webcam
    AVERAGE_IRIS_DIAMETER_MM = 11.7  # Human average
    
    # Blink detection thresholds
    EAR_BLINK_THRESHOLD = 0.21
    EAR_OPEN_THRESHOLD = 0.26
    
    def __init__(
        self,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
        refine_landmarks: bool = True,  # Enable iris tracking
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None
    ):
        """
        Initialize the oculometric tracker.
        
        Args:
            max_num_faces: Maximum number of faces to track
            min_detection_confidence: Face detection confidence threshold
            min_tracking_confidence: Landmark tracking confidence threshold
            refine_landmarks: Enable iris landmark refinement
            camera_matrix: 3x3 camera intrinsic matrix (optional)
            dist_coeffs: Camera distortion coefficients (optional)
        """
        if not MEDIAPIPE_AVAILABLE:
            raise ImportError("MediaPipe is required. Install with: pip install mediapipe")
        
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,  # Enables iris landmarks
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # Camera calibration
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        
        # Frame counter
        self.frame_count = 0
        
        # Blink state tracking
        self.blink_state = "open"
        self.blink_start_time = None
        self.ear_history = deque(maxlen=10)
        
        # Gaze calibration offsets
        self.gaze_offset = np.array([0.0, 0.0])
        
        logger.info("OculometricTracker initialized with iris refinement=%s", refine_landmarks)
    
    def process_frame(self, frame: np.ndarray, timestamp: Optional[float] = None) -> EyeFrame:
        """
        Process a single video frame and extract eye measurements.
        
        Args:
            frame: BGR image from camera (numpy array)
            timestamp: Optional timestamp (defaults to current time)
            
        Returns:
            EyeFrame containing all extracted measurements
        """
        if timestamp is None:
            timestamp = time.time()
        
        self.frame_count += 1
        
        # Initialize output
        eye_frame = EyeFrame(
            timestamp=timestamp,
            frame_number=self.frame_count
        )
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        
        # Process with MediaPipe
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            eye_frame.face_detected = False
            eye_frame.quality_score = 0.0
            return eye_frame
        
        eye_frame.face_detected = True
        face_landmarks = results.multi_face_landmarks[0]
        
        # Extract landmark coordinates as numpy array
        landmarks = np.array([
            [lm.x * w, lm.y * h, lm.z * w]  # Scale z by width for approx depth
            for lm in face_landmarks.landmark
        ])
        eye_frame.landmarks = landmarks
        
        # Extract pupil/iris measurements
        eye_frame.left_pupil = self._extract_pupil(
            landmarks, LEFT_IRIS_INDICES, "left", timestamp
        )
        eye_frame.right_pupil = self._extract_pupil(
            landmarks, RIGHT_IRIS_INDICES, "right", timestamp
        )
        
        # Calculate eye openness (EAR) for blink detection
        eye_frame.eye_openness = self._calculate_eye_openness(landmarks)
        
        # Estimate gaze direction
        eye_frame.gaze = self._estimate_gaze(landmarks, w, h)
        
        # Calculate quality score
        eye_frame.quality_score = self._calculate_quality(eye_frame)
        
        return eye_frame
    
    def _extract_pupil(
        self,
        landmarks: np.ndarray,
        iris_indices: List[int],
        eye_side: str,
        timestamp: float
    ) -> PupilMeasurement:
        """
        Extract pupil center and diameter from iris landmarks.
        
        MediaPipe iris landmarks form a diamond shape around the iris.
        The center is estimated as the centroid, and diameter from the span.
        """
        # Get iris landmark coordinates
        iris_points = landmarks[iris_indices, :2]  # x, y only
        
        # Calculate center as centroid
        center = np.mean(iris_points, axis=0)
        
        # Calculate diameter from horizontal and vertical spans
        horizontal_span = np.linalg.norm(iris_points[0] - iris_points[2])
        vertical_span = np.linalg.norm(iris_points[1] - iris_points[3])
        diameter_px = (horizontal_span + vertical_span) / 2
        
        # Estimate real-world diameter using known iris size
        # pupil/iris ratio typically 0.2-0.8 depending on light
        # This is approximate without proper calibration
        iris_diameter_px = diameter_px * 1.5  # Iris is larger than measured points
        mm_per_px = self.AVERAGE_IRIS_DIAMETER_MM / iris_diameter_px
        diameter_mm = diameter_px * mm_per_px
        
        # Normalize center coordinates
        frame_height = 720  # Default assumption
        center_normalized = center / frame_height
        
        return PupilMeasurement(
            center_x=float(center_normalized[0]),
            center_y=float(center_normalized[1]),
            diameter_px=float(diameter_px),
            diameter_mm=float(diameter_mm),
            confidence=0.85,  # MediaPipe doesn't provide per-landmark confidence
            timestamp=timestamp
        )
    
    def _calculate_eye_openness(self, landmarks: np.ndarray) -> EyeOpenness:
        """
        Calculate Eye Aspect Ratio (EAR) for blink detection.
        
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        
        Where p1-p6 are the eye corner and eyelid landmarks.
        """
        # Left eye EAR
        left_ear = self._compute_ear(landmarks, LEFT_EYE_EAR_INDICES)
        
        # Right eye EAR
        right_ear = self._compute_ear(landmarks, RIGHT_EYE_EAR_INDICES)
        
        avg_ear = (left_ear + right_ear) / 2
        
        # Update EAR history for PERCLOS calculation
        self.ear_history.append(avg_ear)
        
        # Calculate PERCLOS (percentage of time eyes are >80% closed)
        # Here we use EAR < 0.15 as ~80% closure
        perclos_threshold = 0.15
        frames_closed = sum(1 for ear in self.ear_history if ear < perclos_threshold)
        perclos = frames_closed / len(self.ear_history) if self.ear_history else 0.0
        
        # Blink detection
        is_blink = avg_ear < self.EAR_BLINK_THRESHOLD
        
        return EyeOpenness(
            left_ear=left_ear,
            right_ear=right_ear,
            avg_ear=avg_ear,
            perclos=perclos,
            is_blink=is_blink
        )
    
    def _compute_ear(self, landmarks: np.ndarray, indices: List[int]) -> float:
        """Compute Eye Aspect Ratio for given eye landmarks."""
        pts = landmarks[indices, :2]
        
        # Vertical distances
        v1 = np.linalg.norm(pts[1] - pts[5])
        v2 = np.linalg.norm(pts[2] - pts[4])
        
        # Horizontal distance
        h = np.linalg.norm(pts[0] - pts[3])
        
        if h < 1e-6:
            return 0.0
        
        ear = (v1 + v2) / (2.0 * h)
        return float(ear)
    
    def _estimate_gaze(
        self,
        landmarks: np.ndarray,
        frame_width: int,
        frame_height: int
    ) -> GazeVector:
        """
        Estimate 3D gaze direction from eye landmarks.
        
        Uses a simplified geometric model based on:
        - Iris position relative to eye corners
        - Head pose estimation from face landmarks
        """
        # Get eye corner and iris positions
        left_corner = landmarks[33, :2]   # Right eye inner corner
        right_corner = landmarks[133, :2]  # Right eye outer corner
        right_iris = np.mean(landmarks[RIGHT_IRIS_INDICES, :2], axis=0)
        
        left_corner_l = landmarks[362, :2]  # Left eye inner corner  
        right_corner_l = landmarks[263, :2]  # Left eye outer corner
        left_iris = np.mean(landmarks[LEFT_IRIS_INDICES, :2], axis=0)
        
        # Calculate horizontal gaze for each eye
        # Iris position relative to eye corners (0 = left corner, 1 = right corner)
        right_eye_width = np.linalg.norm(right_corner - left_corner)
        left_eye_width = np.linalg.norm(right_corner_l - left_corner_l)
        
        if right_eye_width > 1 and left_eye_width > 1:
            right_gaze_h = (right_iris[0] - left_corner[0]) / right_eye_width
            left_gaze_h = (left_iris[0] - left_corner_l[0]) / left_eye_width
            
            # Average and convert to degrees (approximate)
            avg_gaze_h = (right_gaze_h + left_gaze_h) / 2
            yaw = (avg_gaze_h - 0.5) * 60  # ±30 degrees range
        else:
            yaw = 0.0
        
        # Vertical gaze (simplified)
        # Use iris vertical position relative to eye center
        right_eye_center = (left_corner + right_corner) / 2
        left_eye_center = (left_corner_l + right_corner_l) / 2
        
        right_gaze_v = right_iris[1] - right_eye_center[1]
        left_gaze_v = left_iris[1] - left_eye_center[1]
        avg_gaze_v = (right_gaze_v + left_gaze_v) / 2
        pitch = avg_gaze_v * 0.5  # Scale to degrees (approximate)
        
        # Point of regard on screen (normalized)
        por_x = 0.5 + yaw / 60  # Map to 0-1
        por_y = 0.5 + pitch / 40
        
        return GazeVector(
            yaw=float(yaw) + self.gaze_offset[0],
            pitch=float(pitch) + self.gaze_offset[1],
            point_of_regard_x=float(np.clip(por_x, 0, 1)),
            point_of_regard_y=float(np.clip(por_y, 0, 1)),
            confidence=0.75
        )
    
    def _calculate_quality(self, eye_frame: EyeFrame) -> float:
        """
        Calculate overall quality score for the frame.
        
        Considers:
        - Face detection confidence
        - Pupil detection quality
        - Eye visibility (not closed)
        """
        if not eye_frame.face_detected:
            return 0.0
        
        score = 0.5  # Base score for face detection
        
        # Add for pupil detection
        if eye_frame.left_pupil and eye_frame.left_pupil.confidence > 0.5:
            score += 0.15
        if eye_frame.right_pupil and eye_frame.right_pupil.confidence > 0.5:
            score += 0.15
        
        # Add for eye openness
        if eye_frame.eye_openness and not eye_frame.eye_openness.is_blink:
            score += 0.1
            if eye_frame.eye_openness.avg_ear > self.EAR_OPEN_THRESHOLD:
                score += 0.1
        
        return min(score, 1.0)
    
    def calibrate_gaze(self, known_target: Tuple[float, float], measured_gaze: GazeVector):
        """
        Calibrate gaze estimation using a known target position.
        
        Args:
            known_target: (x, y) normalized screen coordinates where user looked
            measured_gaze: The gaze measurement at that time
        """
        expected_yaw = (known_target[0] - 0.5) * 60
        expected_pitch = (known_target[1] - 0.5) * 40
        
        self.gaze_offset[0] = expected_yaw - measured_gaze.yaw
        self.gaze_offset[1] = expected_pitch - measured_gaze.pitch
        
        logger.info("Gaze calibrated. Offsets: yaw=%.2f, pitch=%.2f", 
                   self.gaze_offset[0], self.gaze_offset[1])
    
    def close(self):
        """Release resources."""
        self.face_mesh.close()


# =============================================================================
# TEMPORAL FEATURE EXTRACTOR
# =============================================================================

class TemporalFeatureExtractor:
    """
    Extracts temporal features from a sequence of EyeFrame measurements.
    
    Detects and quantifies:
    - Saccades (rapid eye movements)
    - Smooth pursuit quality
    - Blinks and PERCLOS
    - Horizontal Gaze Nystagmus (HGN)
    - Pupillary dynamics
    """
    
    # Saccade detection thresholds
    SACCADE_VELOCITY_THRESHOLD = 30.0  # degrees/second
    SACCADE_MIN_DURATION_MS = 20
    SACCADE_MAX_DURATION_MS = 200
    
    # HGN detection parameters
    HGN_DETECTION_ANGLE = 40  # degrees from center
    HGN_FREQUENCY_MIN = 1.0  # Hz
    HGN_FREQUENCY_MAX = 4.0  # Hz
    
    def __init__(
        self,
        window_duration_s: float = 5.0,
        sample_rate_hz: float = 60.0
    ):
        """
        Initialize temporal feature extractor.
        
        Args:
            window_duration_s: Analysis window duration in seconds
            sample_rate_hz: Expected frame rate
        """
        self.window_duration_s = window_duration_s
        self.sample_rate_hz = sample_rate_hz
        
        # Frame buffer
        buffer_size = int(window_duration_s * sample_rate_hz)
        self.frame_buffer: deque[EyeFrame] = deque(maxlen=buffer_size)
        
        # Event buffers
        self.saccade_events: List[SaccadeEvent] = []
        self.blink_events: List[BlinkEvent] = []
        
        # State for event detection
        self.in_saccade = False
        self.saccade_start_idx = 0
        self.in_blink = False
        self.blink_start_time = 0.0
        
        # Previous frame for velocity calculation
        self.prev_gaze = None
        self.prev_timestamp = None
        
        logger.info("TemporalFeatureExtractor initialized: window=%.1fs, rate=%.0fHz",
                   window_duration_s, sample_rate_hz)
    
    def add_frame(self, frame: EyeFrame) -> Optional[TemporalFeatures]:
        """
        Add a new frame to the buffer and optionally compute features.
        
        Returns:
            TemporalFeatures if buffer is full, else None
        """
        self.frame_buffer.append(frame)
        
        # Detect events in real-time
        self._detect_saccade(frame)
        self._detect_blink(frame)
        
        # Update previous frame reference
        if frame.gaze:
            self.prev_gaze = frame.gaze
            self.prev_timestamp = frame.timestamp
        
        # Only compute full features when buffer is full
        if len(self.frame_buffer) >= self.frame_buffer.maxlen:
            return self.compute_features()
        
        return None
    
    def _detect_saccade(self, frame: EyeFrame):
        """Detect saccade events based on gaze velocity."""
        if not frame.gaze or self.prev_gaze is None or self.prev_timestamp is None:
            return
        
        # Calculate gaze velocity
        dt = frame.timestamp - self.prev_timestamp
        if dt <= 0:
            return
        
        d_yaw = frame.gaze.yaw - self.prev_gaze.yaw
        d_pitch = frame.gaze.pitch - self.prev_gaze.pitch
        velocity = np.sqrt(d_yaw**2 + d_pitch**2) / dt  # degrees/second
        
        # State machine for saccade detection
        if not self.in_saccade and velocity > self.SACCADE_VELOCITY_THRESHOLD:
            # Saccade onset
            self.in_saccade = True
            self.saccade_start_idx = len(self.frame_buffer) - 1
            self.saccade_start_gaze = self.prev_gaze
            self.saccade_start_time = self.prev_timestamp
            self.saccade_peak_velocity = velocity
            
        elif self.in_saccade:
            # Update peak velocity
            self.saccade_peak_velocity = max(self.saccade_peak_velocity, velocity)
            
            if velocity < self.SACCADE_VELOCITY_THRESHOLD:
                # Saccade offset
                self.in_saccade = False
                duration_ms = (frame.timestamp - self.saccade_start_time) * 1000
                
                if self.SACCADE_MIN_DURATION_MS <= duration_ms <= self.SACCADE_MAX_DURATION_MS:
                    # Valid saccade
                    amplitude = np.sqrt(
                        (frame.gaze.yaw - self.saccade_start_gaze.yaw)**2 +
                        (frame.gaze.pitch - self.saccade_start_gaze.pitch)**2
                    )
                    direction = np.degrees(np.arctan2(
                        frame.gaze.pitch - self.saccade_start_gaze.pitch,
                        frame.gaze.yaw - self.saccade_start_gaze.yaw
                    ))
                    
                    self.saccade_events.append(SaccadeEvent(
                        start_time=self.saccade_start_time,
                        end_time=frame.timestamp,
                        duration_ms=duration_ms,
                        amplitude_deg=amplitude,
                        peak_velocity_deg_s=self.saccade_peak_velocity,
                        direction_deg=direction,
                        latency_ms=0.0,  # Requires stimulus info
                        accuracy=1.0  # Requires target info
                    ))
    
    def _detect_blink(self, frame: EyeFrame):
        """Detect blink events based on eye openness."""
        if not frame.eye_openness:
            return
        
        if not self.in_blink and frame.eye_openness.is_blink:
            # Blink onset
            self.in_blink = True
            self.blink_start_time = frame.timestamp
            self.blink_ear_before = self.ear_history[-1] if hasattr(self, 'ear_history') else 0.3
            
        elif self.in_blink and not frame.eye_openness.is_blink:
            # Blink offset
            self.in_blink = False
            duration_ms = (frame.timestamp - self.blink_start_time) * 1000
            
            if 50 < duration_ms < 500:  # Valid blink duration
                self.blink_events.append(BlinkEvent(
                    start_time=self.blink_start_time,
                    end_time=frame.timestamp,
                    duration_ms=duration_ms,
                    closure_velocity=0.0,  # Would need higher frame rate to calculate
                    opening_velocity=0.0,
                    amplitude=1.0 - frame.eye_openness.avg_ear
                ))
        
        # Store EAR history for velocity calculation
        if not hasattr(self, 'ear_history'):
            self.ear_history = deque(maxlen=10)
        self.ear_history.append(frame.eye_openness.avg_ear)
    
    def compute_features(self) -> TemporalFeatures:
        """
        Compute all temporal features from the current buffer.
        
        Returns:
            TemporalFeatures with all computed metrics
        """
        frames = list(self.frame_buffer)
        timestamps = [f.timestamp for f in frames]
        
        features = TemporalFeatures(
            window_duration_s=timestamps[-1] - timestamps[0] if timestamps else 0,
            timestamp=timestamps[-1] if timestamps else time.time()
        )
        
        # Compute HGN metrics
        self._compute_hgn_metrics(frames, features)
        
        # Compute saccade metrics
        self._compute_saccade_metrics(features)
        
        # Compute smooth pursuit metrics (requires target trajectory)
        self._compute_pursuit_metrics(frames, features)
        
        # Compute blink metrics
        self._compute_blink_metrics(frames, features)
        
        # Compute pupil metrics
        self._compute_pupil_metrics(frames, features)
        
        # Build feature vector for ML model
        features.feature_vector = self._build_feature_vector(features)
        
        return features
    
    def _compute_hgn_metrics(self, frames: List[EyeFrame], features: TemporalFeatures):
        """
        Detect and quantify Horizontal Gaze Nystagmus.
        
        HGN is characterized by involuntary oscillations when gaze
        is held at an angle from center (typically during lateral gaze).
        """
        # Extract gaze yaw values
        yaw_values = []
        times = []
        for f in frames:
            if f.gaze and f.gaze.confidence > 0.5:
                yaw_values.append(f.gaze.yaw)
                times.append(f.timestamp)
        
        if len(yaw_values) < 30:  # Need sufficient data
            return
        
        yaw_array = np.array(yaw_values)
        time_array = np.array(times)
        
        # Find periods where gaze is held at lateral angles
        lateral_mask = np.abs(yaw_array) > 25  # Looking >25° left or right
        
        if not np.any(lateral_mask):
            features.hgn_detected = False
            return
        
        # Analyze oscillations in lateral gaze regions
        lateral_yaw = yaw_array[lateral_mask]
        lateral_time = time_array[lateral_mask]
        
        if len(lateral_yaw) < 10:
            return
        
        # Detrend to isolate oscillations
        detrended = lateral_yaw - np.mean(lateral_yaw)
        
        # Calculate oscillation amplitude (peak-to-peak)
        amplitude = (np.max(detrended) - np.min(detrended)) / 2
        
        # Estimate frequency using zero-crossings
        zero_crossings = np.where(np.diff(np.sign(detrended)))[0]
        if len(zero_crossings) > 2:
            periods = np.diff(lateral_time[zero_crossings])
            avg_period = np.mean(periods)
            frequency = 0.5 / avg_period if avg_period > 0 else 0  # Half period per zero crossing
        else:
            frequency = 0
        
        # Determine HGN detection
        features.hgn_amplitude = float(amplitude)
        features.hgn_frequency = float(frequency)
        
        # HGN is detected if amplitude > threshold and frequency in nystagmus range
        if amplitude > 1.0 and self.HGN_FREQUENCY_MIN <= frequency <= self.HGN_FREQUENCY_MAX:
            features.hgn_detected = True
            # Onset angle is the minimum angle where HGN appears
            features.hgn_onset_angle = float(np.min(np.abs(yaw_array[lateral_mask])))
        
        # Composite HGN score
        amplitude_score = min(amplitude / 5.0, 1.0)
        freq_score = 1.0 if self.HGN_FREQUENCY_MIN <= frequency <= self.HGN_FREQUENCY_MAX else 0.5
        onset_score = max(0, 1.0 - features.hgn_onset_angle / 45)  # Earlier onset = higher score
        
        features.hgn_score = 0.4 * amplitude_score + 0.25 * freq_score + 0.35 * onset_score
    
    def _compute_saccade_metrics(self, features: TemporalFeatures):
        """Compute aggregate saccade metrics from detected events."""
        # Filter to events within current window
        window_start = features.timestamp - self.window_duration_s
        recent_saccades = [s for s in self.saccade_events if s.start_time >= window_start]
        
        features.saccade_count = len(recent_saccades)
        
        if recent_saccades:
            features.saccade_avg_velocity = float(np.mean([s.peak_velocity_deg_s for s in recent_saccades]))
            features.saccade_avg_latency = float(np.mean([s.latency_ms for s in recent_saccades]))
            features.saccade_avg_accuracy = float(np.mean([s.accuracy for s in recent_saccades]))
        
        # Clean up old events
        self.saccade_events = recent_saccades
    
    def _compute_pursuit_metrics(self, frames: List[EyeFrame], features: TemporalFeatures):
        """
        Compute smooth pursuit metrics.
        
        Note: Full pursuit analysis requires knowledge of target trajectory.
        This provides a basic approximation based on gaze smoothness.
        """
        # Extract gaze time series
        gaze_x = []
        gaze_y = []
        for f in frames:
            if f.gaze and f.gaze.confidence > 0.5:
                gaze_x.append(f.gaze.yaw)
                gaze_y.append(f.gaze.pitch)
        
        if len(gaze_x) < 30:
            return
        
        gaze_x = np.array(gaze_x)
        gaze_y = np.array(gaze_y)
        
        # Calculate velocity profile
        velocities = np.sqrt(np.diff(gaze_x)**2 + np.diff(gaze_y)**2) * self.sample_rate_hz
        
        # Smooth pursuit is characterized by relatively constant velocity
        # High velocity variance indicates catch-up saccades
        velocity_cv = np.std(velocities) / (np.mean(velocities) + 1e-6)
        
        # Estimate gain (would need target velocity for true calculation)
        # Here we use smoothness as a proxy
        features.pursuit_gain = float(1.0 / (1.0 + velocity_cv))
        features.pursuit_rms_error = float(np.std(gaze_x) + np.std(gaze_y))  # Approximate
        
        # Count catch-up saccades (high velocity transients)
        saccade_threshold = np.percentile(velocities, 90)
        features.pursuit_catch_up_count = int(np.sum(velocities > saccade_threshold))
    
    def _compute_blink_metrics(self, frames: List[EyeFrame], features: TemporalFeatures):
        """Compute blink-related metrics."""
        # Filter to events within current window
        window_start = features.timestamp - self.window_duration_s
        recent_blinks = [b for b in self.blink_events if b.start_time >= window_start]
        
        features.blink_count = len(recent_blinks)
        features.blink_rate_per_min = len(recent_blinks) * (60.0 / self.window_duration_s)
        
        if recent_blinks:
            features.blink_avg_duration_ms = float(np.mean([b.duration_ms for b in recent_blinks]))
            
            # Blink interval variability
            if len(recent_blinks) > 1:
                intervals = np.diff([b.start_time for b in recent_blinks])
                features.blink_interval_cv = float(np.std(intervals) / (np.mean(intervals) + 1e-6))
        
        # PERCLOS from frame data
        ear_values = [f.eye_openness.avg_ear for f in frames if f.eye_openness]
        if ear_values:
            features.perclos = float(np.mean([1 if ear < 0.15 else 0 for ear in ear_values]))
        
        # Clean up old events
        self.blink_events = recent_blinks
    
    def _compute_pupil_metrics(self, frames: List[EyeFrame], features: TemporalFeatures):
        """Compute pupil diameter statistics."""
        left_diameters = []
        right_diameters = []
        
        for f in frames:
            if f.left_pupil and f.left_pupil.confidence > 0.5:
                left_diameters.append(f.left_pupil.diameter_mm)
            if f.right_pupil and f.right_pupil.confidence > 0.5:
                right_diameters.append(f.right_pupil.diameter_mm)
        
        if left_diameters and right_diameters:
            all_diameters = left_diameters + right_diameters
            features.pupil_diameter_mean = float(np.mean(all_diameters))
            features.pupil_diameter_std = float(np.std(all_diameters))
            features.pupil_asymmetry = float(np.abs(np.mean(left_diameters) - np.mean(right_diameters)))
    
    def _build_feature_vector(self, features: TemporalFeatures) -> np.ndarray:
        """
        Build a fixed-size feature vector for ML model input.
        
        Returns:
            numpy array of shape (64,)
        """
        vec = np.zeros(64)
        
        # HGN features (indices 0-7)
        vec[0] = 1.0 if features.hgn_detected else 0.0
        vec[1] = features.hgn_onset_angle / 45.0  # Normalize to 0-1
        vec[2] = features.hgn_amplitude / 10.0
        vec[3] = features.hgn_frequency / 4.0
        vec[4] = features.hgn_score
        
        # Saccade features (indices 8-15)
        vec[8] = features.saccade_count / 50.0
        vec[9] = features.saccade_avg_velocity / 500.0
        vec[10] = features.saccade_avg_latency / 500.0
        vec[11] = features.saccade_avg_accuracy
        vec[12] = features.anti_saccade_error_rate
        
        # Smooth pursuit features (indices 16-23)
        vec[16] = features.pursuit_gain
        vec[17] = features.pursuit_phase_lag / 200.0
        vec[18] = features.pursuit_rms_error / 10.0
        vec[19] = features.pursuit_catch_up_count / 20.0
        
        # PLR features (indices 24-31)
        vec[24] = features.plr_latency_ms / 500.0
        vec[25] = features.plr_constriction_velocity / 5.0
        vec[26] = features.plr_constriction_amplitude / 3.0
        vec[27] = features.plr_t75_ms / 1000.0
        vec[28] = features.plr_index
        
        # Blink features (indices 32-39)
        vec[32] = features.blink_count / 30.0
        vec[33] = features.blink_rate_per_min / 30.0
        vec[34] = features.blink_avg_duration_ms / 500.0
        vec[35] = features.perclos
        vec[36] = features.blink_interval_cv / 2.0
        
        # Pupil features (indices 40-47)
        vec[40] = features.pupil_diameter_mean / 8.0
        vec[41] = features.pupil_diameter_std / 2.0
        vec[42] = features.pupil_asymmetry / 2.0
        
        # Reserved for additional features (indices 48-63)
        
        return np.clip(vec, 0, 1)  # Ensure all values in [0, 1]


# =============================================================================
# MAIN EXECUTION EXAMPLE
# =============================================================================

if __name__ == "__main__":
    """Example usage of the eye tracking module."""
    
    import argparse
    
    parser = argparse.ArgumentParser(description="Oculometric Eye Tracking Demo")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--display", action="store_true", help="Show visualization")
    args = parser.parse_args()
    
    # Initialize tracker
    tracker = OculometricTracker()
    feature_extractor = TemporalFeatureExtractor(window_duration_s=5.0)
    
    # Open camera
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)
    
    print("Starting eye tracking... Press 'q' to quit.")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            eye_frame = tracker.process_frame(frame)
            
            # Add to temporal buffer
            temporal_features = feature_extractor.add_frame(eye_frame)
            
            if temporal_features:
                print(f"\n=== Temporal Features (t={temporal_features.timestamp:.1f}) ===")
                print(f"HGN: detected={temporal_features.hgn_detected}, "
                      f"score={temporal_features.hgn_score:.2f}")
                print(f"Saccades: count={temporal_features.saccade_count}, "
                      f"avg_velocity={temporal_features.saccade_avg_velocity:.1f}°/s")
                print(f"Blinks: rate={temporal_features.blink_rate_per_min:.1f}/min, "
                      f"PERCLOS={temporal_features.perclos:.2%}")
                print(f"Pupil: mean={temporal_features.pupil_diameter_mean:.2f}mm, "
                      f"std={temporal_features.pupil_diameter_std:.2f}mm")
            
            # Display if requested
            if args.display and eye_frame.face_detected:
                display_frame = frame.copy()
                
                # Draw pupil centers
                if eye_frame.left_pupil:
                    cx = int(eye_frame.left_pupil.center_x * frame.shape[1])
                    cy = int(eye_frame.left_pupil.center_y * frame.shape[0])
                    cv2.circle(display_frame, (cx, cy), 5, (0, 255, 0), -1)
                
                if eye_frame.right_pupil:
                    cx = int(eye_frame.right_pupil.center_x * frame.shape[1])
                    cy = int(eye_frame.right_pupil.center_y * frame.shape[0])
                    cv2.circle(display_frame, (cx, cy), 5, (0, 255, 0), -1)
                
                # Draw gaze direction
                if eye_frame.gaze:
                    cv2.putText(display_frame, 
                               f"Gaze: ({eye_frame.gaze.yaw:.1f}, {eye_frame.gaze.pitch:.1f})",
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Draw eye openness
                if eye_frame.eye_openness:
                    cv2.putText(display_frame,
                               f"EAR: {eye_frame.eye_openness.avg_ear:.2f}",
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                cv2.imshow("Eye Tracking", display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
