"""
Anomaly Detection Agent
Uses ML model to confirm anomalies
Determines which category is affected (Engine or Systems)
Routes data to correct Diagnosis Agent
"""
from typing import Dict, Any, Optional, Tuple
from ml_model import detect_anomaly


class AnomalyAgent:
    """
    Detects anomalies using ML model and routes to appropriate diagnosis agent.
    """
    
    def __init__(self):
        """Initialize anomaly detection agent"""
        pass
        
    def analyze_telemetry(self, telemetry: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze telemetry data for anomalies.
        
        Args:
            telemetry: Telemetry dictionary from TelemetryAgent
            
        Returns:
            Dictionary containing anomaly detection results and routing information
        """
        # Combine all sensors into single vector for ML model
        sensor_vector = telemetry['raw_sensors'].copy()
        
        # Call ML model
        anomaly_score, is_anomaly, normalized_scores = detect_anomaly(sensor_vector)
        
        # Determine which category is affected
        category = None
        affected_sensors = []
        
        if is_anomaly:
            # Check engine sensors
            engine_sensors = ['engine_rpm', 'egt', 'fuel_flow', 'oil_pressure', 'vibration_level']
            engine_anomaly_score = sum(normalized_scores.get(s, 0) for s in engine_sensors) / len(engine_sensors)
            
            # Check system sensors
            system_sensors = ['hydraulic_pressure', 'cabin_pressure', 'electrical_bus_voltage', 
                            'brake_temperature', 'actuator_load']
            system_anomaly_score = sum(normalized_scores.get(s, 0) for s in system_sensors) / len(system_sensors)
            
            # Determine primary category
            if engine_anomaly_score > system_anomaly_score:
                category = 'engine'
                affected_sensors = [s for s in engine_sensors if normalized_scores.get(s, 0) > 0.3]
            else:
                category = 'systems'
                affected_sensors = [s for s in system_sensors if normalized_scores.get(s, 0) > 0.3]
                
        result = {
            'is_anomaly': is_anomaly,
            'anomaly_score': anomaly_score,
            'category': category,
            'affected_sensors': affected_sensors,
            'normalized_scores': normalized_scores,
            'telemetry_cycle': telemetry.get('cycle'),
            'routing_target': f'diagnosis_{category}_agent' if category else None
        }
        
        return result
        
    def format_anomaly_output(self, result: Dict[str, Any]) -> str:
        """
        Format anomaly detection result for CLI output.
        
        Args:
            result: Anomaly detection result dictionary
            
        Returns:
            Formatted string for display
        """
        output = []
        if result['is_anomaly']:
            output.append(f"[AnomalyAgent] [WARNING] ANOMALY DETECTED (score={result['anomaly_score']:.2f})")
            output.append(f"  Category: {result['category'].upper()}")
            output.append(f"  Affected Sensors: {', '.join(result['affected_sensors'])}")
            output.append(f"  Routing to: {result['routing_target']}")
        else:
            output.append(f"[AnomalyAgent] [OK] Normal operation (score={result['anomaly_score']:.2f})")
            
        return "\n".join(output)

