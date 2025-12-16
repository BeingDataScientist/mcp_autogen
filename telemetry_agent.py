"""
Telemetry Agent
Generates 10 sensor telemetry data for aircraft monitoring
Groups data into engine_data and system_data
Injects anomalies periodically
"""
import random
import time
from typing import Dict, Any
from datetime import datetime


class TelemetryAgent:
    """
    Generates realistic aircraft telemetry data.
    Creates 10 sensors split into Engine & Propulsion and Aircraft Systems categories.
    """
    
    def __init__(self, anomaly_injection_rate: float = 0.2):
        """
        Initialize telemetry generator.
        
        Args:
            anomaly_injection_rate: Probability of injecting an anomaly (0.0 to 1.0)
        """
        self.anomaly_injection_rate = anomaly_injection_rate
        self.cycle_count = 0
        
        # Normal operating ranges for each sensor
        self.normal_ranges = {
            # Category A: Engine & Propulsion
            'engine_rpm': (2200, 2800),
            'egt': (650, 850),  # Exhaust Gas Temperature (Fahrenheit)
            'fuel_flow': (80, 150),  # Gallons per hour
            'oil_pressure': (50, 70),  # PSI
            'vibration_level': (0.5, 2.5),  # G-force
            
            # Category B: Aircraft Systems
            'hydraulic_pressure': (2200, 2800),  # PSI
            'cabin_pressure': (10.5, 11.5),  # PSI
            'electrical_bus_voltage': (25.0, 27.0),  # Volts
            'brake_temperature': (80, 150),  # Fahrenheit
            'actuator_load': (20, 80)  # Percentage
        }
        
    def generate_telemetry(self) -> Dict[str, Any]:
        """
        Generate a complete telemetry reading with all 10 sensors.
        
        Returns:
            Dictionary containing engine_data, system_data, and raw_sensors
        """
        self.cycle_count += 1
        should_inject_anomaly = random.random() < self.anomaly_injection_rate
        
        # Generate sensor values
        sensors = {}
        
        for sensor_name, (min_val, max_val) in self.normal_ranges.items():
            if should_inject_anomaly and random.random() < 0.3:  # 30% chance per sensor if anomaly cycle
                # Inject anomaly: extreme value outside normal range
                if random.random() < 0.5:
                    # Low anomaly
                    sensors[sensor_name] = min_val * random.uniform(0.3, 0.7)
                else:
                    # High anomaly
                    sensors[sensor_name] = max_val * random.uniform(1.3, 2.0)
            else:
                # Normal value with small random variation
                sensors[sensor_name] = random.uniform(min_val, max_val)
                
        # Group into categories
        engine_data = {
            'engine_rpm': sensors['engine_rpm'],
            'egt': sensors['egt'],
            'fuel_flow': sensors['fuel_flow'],
            'oil_pressure': sensors['oil_pressure'],
            'vibration_level': sensors['vibration_level']
        }
        
        system_data = {
            'hydraulic_pressure': sensors['hydraulic_pressure'],
            'cabin_pressure': sensors['cabin_pressure'],
            'electrical_bus_voltage': sensors['electrical_bus_voltage'],
            'brake_temperature': sensors['brake_temperature'],
            'actuator_load': sensors['actuator_load']
        }
        
        telemetry = {
            'cycle': self.cycle_count,
            'timestamp': datetime.now().isoformat(),
            'engine_data': engine_data,
            'system_data': system_data,
            'raw_sensors': sensors,
            'anomaly_injected': should_inject_anomaly
        }
        
        return telemetry
        
    def format_telemetry_output(self, telemetry: Dict[str, Any]) -> str:
        """
        Format telemetry for CLI output.
        
        Args:
            telemetry: Telemetry dictionary
            
        Returns:
            Formatted string for display
        """
        output = []
        output.append(f"[TelemetryAgent] Cycle {telemetry['cycle']} - {telemetry['timestamp']}")
        output.append("  Engine & Propulsion:")
        for sensor, value in telemetry['engine_data'].items():
            output.append(f"    {sensor}: {value:.2f}")
        output.append("  Aircraft Systems:")
        for sensor, value in telemetry['system_data'].items():
            output.append(f"    {sensor}: {value:.2f}")
            
        if telemetry.get('anomaly_injected'):
            output.append("  [WARNING] ANOMALY INJECTED")
            
        return "\n".join(output)

