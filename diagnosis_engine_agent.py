"""
Engine Diagnosis Agent
Handles Engine & Propulsion anomalies
Uses OpenAI LLM to determine root cause, severity, and time-to-failure
"""
from typing import Dict, Any, Optional
import json
import os
from openai import OpenAI


class DiagnosisEngineAgent:
    """
    Diagnoses engine and propulsion system anomalies using OpenAI LLM.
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
        Diagnose engine anomaly using OpenAI LLM.
        
        Args:
            telemetry: Original telemetry data
            anomaly_result: Anomaly detection result
            
        Returns:
            Dictionary containing diagnosis results
        """
        # Prepare context for LLM
        engine_data = telemetry['engine_data']
        affected_sensors = anomaly_result['affected_sensors']
        anomaly_score = anomaly_result['anomaly_score']
        
        # Build prompt
        prompt = f"""You are an aircraft maintenance expert analyzing engine and propulsion system anomalies.

Telemetry Data:
- Engine RPM: {engine_data['engine_rpm']:.2f}
- Exhaust Gas Temperature (EGT): {engine_data['egt']:.2f}°F
- Fuel Flow: {engine_data['fuel_flow']:.2f} GPH
- Oil Pressure: {engine_data['oil_pressure']:.2f} PSI
- Vibration Level: {engine_data['vibration_level']:.2f} G

Anomaly Detection:
- Anomaly Score: {anomaly_score:.2f}
- Affected Sensors: {', '.join(affected_sensors)}

Analyze this engine anomaly and provide:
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
                    {"role": "system", "content": "You are an expert aircraft maintenance engineer specializing in engine and propulsion systems. Always respond with valid JSON."},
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
            diagnosis['category'] = 'engine'
            diagnosis['anomaly_score'] = anomaly_score
            diagnosis['affected_sensors'] = affected_sensors
            diagnosis['telemetry_cycle'] = telemetry.get('cycle')
            
            return diagnosis
            
        except Exception as e:
            # Fallback diagnosis if LLM fails
            return {
                'root_cause': f"Unable to get LLM diagnosis: {str(e)}. Based on sensor readings, possible engine component malfunction.",
                'severity': 'MEDIUM',
                'time_to_failure_hours': 'N/A',
                'confidence': 50,
                'additional_notes': 'LLM diagnosis failed, using fallback',
                'category': 'engine',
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
        output.append(f"[DiagnosisEngineAgent] Engine Anomaly Diagnosis")
        output.append(f"  Root Cause: {diagnosis.get('root_cause', 'N/A')}")
        output.append(f"  Severity: {diagnosis.get('severity', 'N/A')}")
        output.append(f"  Time-to-Failure: {diagnosis.get('time_to_failure_hours', 'N/A')} hours")
        output.append(f"  Confidence: {diagnosis.get('confidence', 0)}%")
        if diagnosis.get('additional_notes'):
            output.append(f"  Notes: {diagnosis.get('additional_notes')}")
            
        return "\n".join(output)

