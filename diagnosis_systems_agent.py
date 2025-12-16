"""
Systems Diagnosis Agent
Handles Aircraft Systems anomalies
Uses OpenAI LLM to determine root cause, severity, and time-to-failure
"""
from typing import Dict, Any, Optional
import json
import os
from openai import OpenAI


class DiagnosisSystemsAgent:
    """
    Diagnoses aircraft systems anomalies using OpenAI LLM.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize diagnosis agent.
        
        Args:
            api_key: OpenAI API key (if None, reads from OPENAI_API_KEY env var)
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        self.client = OpenAI(api_key=self.api_key)
        
    def diagnose(self, telemetry: Dict[str, Any], anomaly_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Diagnose systems anomaly using OpenAI LLM.
        
        Args:
            telemetry: Original telemetry data
            anomaly_result: Anomaly detection result
            
        Returns:
            Dictionary containing diagnosis results
        """
        # Prepare context for LLM
        system_data = telemetry['system_data']
        affected_sensors = anomaly_result['affected_sensors']
        anomaly_score = anomaly_result['anomaly_score']
        
        # Build prompt
        prompt = f"""You are an aircraft maintenance expert analyzing aircraft systems anomalies.

Telemetry Data:
- Hydraulic Pressure: {system_data['hydraulic_pressure']:.2f} PSI
- Cabin Pressure: {system_data['cabin_pressure']:.2f} PSI
- Electrical Bus Voltage: {system_data['electrical_bus_voltage']:.2f} V
- Brake Temperature: {system_data['brake_temperature']:.2f}°F
- Control Surface Actuator Load: {system_data['actuator_load']:.2f}%

Anomaly Detection:
- Anomaly Score: {anomaly_score:.2f}
- Affected Sensors: {', '.join(affected_sensors)}

Analyze this aircraft systems anomaly and provide:
1. Root Cause: What is the most likely root cause of this anomaly?
2. Severity: Rate severity as LOW, MEDIUM, HIGH, or CRITICAL
3. Time-to-Failure: Estimate hours until potential failure (or "N/A" if not imminent)
4. Confidence: Your confidence level (0-100%)

Respond in JSON format:
{{
    "root_cause": "detailed explanation",
    "severity": "LOW|MEDIUM|HIGH|CRITICAL",
    "time_to_failure_hours": number or "N/A",
    "confidence": 0-100,
    "additional_notes": "any additional observations"
}}"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert aircraft maintenance engineer specializing in aircraft systems (hydraulics, electrical, environmental, etc.). Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=500
            )
            
            # Parse response
            content = response.choices[0].message.content.strip()
            
            # Try to extract JSON from response
            if content.startswith('```json'):
                content = content[7:]
            if content.startswith('```'):
                content = content[3:]
            if content.endswith('```'):
                content = content[:-3]
            content = content.strip()
            
            diagnosis = json.loads(content)
            
            # Add metadata
            diagnosis['category'] = 'systems'
            diagnosis['anomaly_score'] = anomaly_score
            diagnosis['affected_sensors'] = affected_sensors
            diagnosis['telemetry_cycle'] = telemetry.get('cycle')
            
            return diagnosis
            
        except Exception as e:
            # Fallback diagnosis if LLM fails
            return {
                'root_cause': f"Unable to get LLM diagnosis: {str(e)}. Based on sensor readings, possible systems component malfunction.",
                'severity': 'MEDIUM',
                'time_to_failure_hours': 'N/A',
                'confidence': 50,
                'additional_notes': 'LLM diagnosis failed, using fallback',
                'category': 'systems',
                'anomaly_score': anomaly_score,
                'affected_sensors': affected_sensors,
                'telemetry_cycle': telemetry.get('cycle')
            }
            
    def format_diagnosis_output(self, diagnosis: Dict[str, Any]) -> str:
        """
        Format diagnosis result for CLI output.
        
        Args:
            diagnosis: Diagnosis result dictionary
            
        Returns:
            Formatted string for display
        """
        output = []
        output.append(f"[DiagnosisSystemsAgent] Systems Anomaly Diagnosis")
        output.append(f"  Root Cause: {diagnosis.get('root_cause', 'N/A')}")
        output.append(f"  Severity: {diagnosis.get('severity', 'N/A')}")
        output.append(f"  Time-to-Failure: {diagnosis.get('time_to_failure_hours', 'N/A')} hours")
        output.append(f"  Confidence: {diagnosis.get('confidence', 0)}%")
        if diagnosis.get('additional_notes'):
            output.append(f"  Notes: {diagnosis.get('additional_notes')}")
            
        return "\n".join(output)

