"""
MCP-style Shared Memory for Multi-Agent Communication
Central state storage for telemetry, anomalies, diagnoses, and resolutions
"""
from typing import Dict, List, Any, Optional
from datetime import datetime
import threading


class SharedMemory:
    """
    Thread-safe shared memory implementing MCP principles.
    Acts as central context storage for all agents.
    """
    
    def __init__(self):
        self._lock = threading.Lock()
        self._telemetry_history: List[Dict[str, Any]] = []
        self._current_telemetry: Optional[Dict[str, Any]] = None
        self._anomaly_results: List[Dict[str, Any]] = []
        self._current_anomaly: Optional[Dict[str, Any]] = None
        self._diagnosis_results: List[Dict[str, Any]] = []
        self._current_diagnosis: Optional[Dict[str, Any]] = None
        self._resolution_results: List[Dict[str, Any]] = []
        self._current_resolution: Optional[Dict[str, Any]] = None
        
    def store_telemetry(self, telemetry: Dict[str, Any]) -> None:
        """Store telemetry data with timestamp"""
        with self._lock:
            telemetry['timestamp'] = datetime.now().isoformat()
            self._current_telemetry = telemetry
            self._telemetry_history.append(telemetry.copy())
            
    def get_current_telemetry(self) -> Optional[Dict[str, Any]]:
        """Get the most recent telemetry data"""
        with self._lock:
            return self._current_telemetry.copy() if self._current_telemetry else None
            
    def store_anomaly(self, anomaly: Dict[str, Any]) -> None:
        """Store anomaly detection result"""
        with self._lock:
            anomaly['timestamp'] = datetime.now().isoformat()
            self._current_anomaly = anomaly
            self._anomaly_results.append(anomaly.copy())
            
    def get_current_anomaly(self) -> Optional[Dict[str, Any]]:
        """Get the most recent anomaly result"""
        with self._lock:
            return self._current_anomaly.copy() if self._current_anomaly else None
            
    def store_diagnosis(self, diagnosis: Dict[str, Any]) -> None:
        """Store diagnosis result"""
        with self._lock:
            diagnosis['timestamp'] = datetime.now().isoformat()
            self._current_diagnosis = diagnosis
            self._diagnosis_results.append(diagnosis.copy())
            
    def get_current_diagnosis(self) -> Optional[Dict[str, Any]]:
        """Get the most recent diagnosis result"""
        with self._lock:
            return self._current_diagnosis.copy() if self._current_diagnosis else None
            
    def store_resolution(self, resolution: Dict[str, Any]) -> None:
        """Store resolution action"""
        with self._lock:
            resolution['timestamp'] = datetime.now().isoformat()
            self._current_resolution = resolution
            self._resolution_results.append(resolution.copy())
            
    def get_current_resolution(self) -> Optional[Dict[str, Any]]:
        """Get the most recent resolution result"""
        with self._lock:
            return self._current_resolution.copy() if self._current_resolution else None
            
    def get_full_context(self) -> Dict[str, Any]:
        """Get complete context for agent decision-making"""
        with self._lock:
            return {
                'telemetry': self._current_telemetry,
                'anomaly': self._current_anomaly,
                'diagnosis': self._current_diagnosis,
                'resolution': self._current_resolution,
                'history_count': {
                    'telemetry': len(self._telemetry_history),
                    'anomalies': len(self._anomaly_results),
                    'diagnoses': len(self._diagnosis_results),
                    'resolutions': len(self._resolution_results)
                }
            }
            
    def clear_current_state(self) -> None:
        """Clear current state (keep history)"""
        with self._lock:
            self._current_telemetry = None
            self._current_anomaly = None
            self._current_diagnosis = None
            self._current_resolution = None

