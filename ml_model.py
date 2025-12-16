"""
ML Anomaly Detection Model
Implements Isolation Forest for sensor anomaly detection
Acts as a tool callable by agents
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class AnomalyDetector:
    """
    Isolation Forest-based anomaly detector for aircraft sensors.
    Provides anomaly scores and binary classification.
    """
    
    def __init__(self, contamination: float = 0.1, random_state: int = 42):
        """
        Initialize the anomaly detector.
        
        Args:
            contamination: Expected proportion of anomalies (0.0 to 0.5)
            random_state: Random seed for reproducibility
        """
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100
        )
        self.is_fitted = False
        self.feature_names = []
        
    def fit(self, training_data: List[Dict[str, float]]) -> None:
        """
        Train the model on historical telemetry data.
        
        Args:
            training_data: List of telemetry dictionaries with sensor values
        """
        if not training_data:
            raise ValueError("Training data cannot be empty")
            
        # Extract feature names from first sample
        self.feature_names = list(training_data[0].keys())
        
        # Convert to numpy array
        X = np.array([[sample[feature] for feature in self.feature_names] 
                     for sample in training_data])
        
        # Train the model
        self.model.fit(X)
        self.is_fitted = True
        
    def detect_anomaly(self, sensor_vector: Dict[str, float]) -> Tuple[float, bool, Dict[str, float]]:
        """
        Detect anomalies in sensor data.
        
        Args:
            sensor_vector: Dictionary of sensor name -> value
            
        Returns:
            Tuple of (anomaly_score, is_anomaly, normalized_scores)
            - anomaly_score: Higher = more anomalous (0-1 range, normalized)
            - is_anomaly: Boolean indicating if anomaly detected
            - normalized_scores: Per-sensor contribution scores
        """
        if not self.is_fitted:
            # If not fitted, use simple threshold-based detection
            return self._simple_detection(sensor_vector)
            
        # Ensure all features are present
        missing_features = set(self.feature_names) - set(sensor_vector.keys())
        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")
            
        # Convert to numpy array
        X = np.array([[sensor_vector[feature] for feature in self.feature_names]])
        
        # Get anomaly score (negative = anomaly, positive = normal)
        score = self.model.score_samples(X)[0]
        
        # Get prediction (-1 = anomaly, 1 = normal)
        prediction = self.model.predict(X)[0]
        
        # Normalize score to 0-1 range (higher = more anomalous)
        # Isolation Forest scores are typically in range [-0.5, 0.5]
        # We normalize to [0, 1] where 0.5+ indicates anomaly
        normalized_score = max(0.0, min(1.0, (0.5 - score) * 2))
        
        is_anomaly = prediction == -1 or normalized_score > 0.6
        
        # Calculate per-sensor contribution (simplified)
        normalized_scores = {}
        for feature in self.feature_names:
            # Simple heuristic: deviation from mean
            value = sensor_vector[feature]
            # Use relative deviation as contribution
            normalized_scores[feature] = abs(value) / (abs(value) + 1.0)
            
        return normalized_score, is_anomaly, normalized_scores
        
    def _simple_detection(self, sensor_vector: Dict[str, float]) -> Tuple[float, bool, Dict[str, float]]:
        """
        Simple threshold-based detection when model is not fitted.
        Uses predefined thresholds for each sensor type.
        """
        thresholds = {
            'engine_rpm': (2000, 3000),
            'egt': (600, 900),
            'fuel_flow': (50, 200),
            'oil_pressure': (40, 80),
            'vibration_level': (0, 5),
            'hydraulic_pressure': (2000, 3000),
            'cabin_pressure': (10, 12),
            'electrical_bus_voltage': (24, 28),
            'brake_temperature': (50, 200),
            'actuator_load': (0, 100)
        }
        
        anomaly_score = 0.0
        is_anomaly = False
        normalized_scores = {}
        
        for sensor, value in sensor_vector.items():
            if sensor in thresholds:
                min_val, max_val = thresholds[sensor]
                if value < min_val or value > max_val:
                    deviation = max(
                        abs(value - min_val) / min_val if min_val > 0 else 0,
                        abs(value - max_val) / max_val if max_val > 0 else 0
                    )
                    normalized_scores[sensor] = min(1.0, deviation)
                    anomaly_score = max(anomaly_score, normalized_scores[sensor])
                    is_anomaly = True
                else:
                    normalized_scores[sensor] = 0.0
            else:
                normalized_scores[sensor] = 0.0
                
        return anomaly_score, is_anomaly, normalized_scores


# Global instance for agent access
_anomaly_detector = AnomalyDetector()


def get_anomaly_detector() -> AnomalyDetector:
    """Get the global anomaly detector instance"""
    return _anomaly_detector


def detect_anomaly(sensor_vector: Dict[str, float]) -> Tuple[float, bool, Dict[str, float]]:
    """
    Convenience function for agents to call anomaly detection.
    
    Args:
        sensor_vector: Dictionary of sensor name -> value
        
    Returns:
        Tuple of (anomaly_score, is_anomaly, normalized_scores)
    """
    return _anomaly_detector.detect_anomaly(sensor_vector)

