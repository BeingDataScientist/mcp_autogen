"""
Resolution Engine Agent
Generates corrective actions for engine issues
Outputs step-by-step maintenance recommendations
Uses JSON structured output
"""
from typing import Dict, Any, Optional
import json
import os
from openai import OpenAI


class ResolutionEngineAgent:
    """
    Generates resolution actions for engine and propulsion anomalies.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize resolution agent.
        
        Args:
            api_key: OpenAI API key (if None, reads from OPENAI_API_KEY env var)
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        self.client = OpenAI(api_key=self.api_key)
        
    def generate_resolution(self, telemetry: Dict[str, Any], 
                          anomaly_result: Dict[str, Any],
                          diagnosis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate resolution actions for engine anomaly.
        
        Args:
            telemetry: Original telemetry data
            anomaly_result: Anomaly detection result
            diagnosis: Diagnosis result
            
        Returns:
            Dictionary containing resolution actions
        """
        # Build prompt
        prompt = f"""You are an aircraft maintenance expert providing corrective actions for engine issues.

Diagnosis Summary:
- Root Cause: {diagnosis.get('root_cause', 'N/A')}
- Severity: {diagnosis.get('severity', 'N/A')}
- Time-to-Failure: {diagnosis.get('time_to_failure_hours', 'N/A')} hours
- Affected Sensors: {', '.join(anomaly_result.get('affected_sensors', []))}

Current Engine Telemetry:
- Engine RPM: {telemetry['engine_data']['engine_rpm']:.2f}
- EGT: {telemetry['engine_data']['egt']:.2f}°F
- Fuel Flow: {telemetry['engine_data']['fuel_flow']:.2f} GPH
- Oil Pressure: {telemetry['engine_data']['oil_pressure']:.2f} PSI
- Vibration: {telemetry['engine_data']['vibration_level']:.2f} G

Generate a detailed resolution plan with step-by-step maintenance recommendations.
Include priority level, estimated time, and required resources.

Respond in JSON format:
{{
    "priority": "IMMEDIATE|HIGH|MEDIUM|LOW",
    "estimated_repair_time_hours": number,
    "required_resources": ["resource1", "resource2"],
    "actions": [
        {{
            "step": 1,
            "action": "detailed action description",
            "duration_minutes": number,
            "critical": true/false
        }}
    ],
    "safety_notes": "important safety considerations",
    "follow_up_actions": ["action1", "action2"]
}}"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert aircraft maintenance engineer. Provide practical, actionable maintenance steps. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=800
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
            
            resolution = json.loads(content)
            
            # Add metadata
            resolution['category'] = 'engine'
            resolution['diagnosis_id'] = diagnosis.get('telemetry_cycle')
            resolution['severity'] = diagnosis.get('severity')
            
            return resolution
            
        except Exception as e:
            # Fallback resolution if LLM fails
            return {
                'priority': 'MEDIUM',
                'estimated_repair_time_hours': 4,
                'required_resources': ['Maintenance crew', 'Diagnostic tools'],
                'actions': [
                    {
                        'step': 1,
                        'action': f"Investigate engine anomaly: {diagnosis.get('root_cause', 'Unknown cause')}",
                        'duration_minutes': 60,
                        'critical': True
                    },
                    {
                        'step': 2,
                        'action': 'Perform visual inspection of affected components',
                        'duration_minutes': 30,
                        'critical': False
                    }
                ],
                'safety_notes': 'Ensure aircraft is properly secured before maintenance',
                'follow_up_actions': ['Monitor sensor readings', 'Schedule follow-up inspection'],
                'category': 'engine',
                'diagnosis_id': diagnosis.get('telemetry_cycle'),
                'severity': diagnosis.get('severity'),
                'error': f'LLM resolution failed: {str(e)}'
            }
            
    def format_resolution_output(self, resolution: Dict[str, Any]) -> str:
        """
        Format resolution result for CLI output.
        
        Args:
            resolution: Resolution result dictionary
            
        Returns:
            Formatted string for display
        """
        output = []
        output.append(f"[ResolutionEngineAgent] Engine Resolution Plan")
        output.append(f"  Priority: {resolution.get('priority', 'N/A')}")
        output.append(f"  Estimated Repair Time: {resolution.get('estimated_repair_time_hours', 'N/A')} hours")
        output.append(f"  Required Resources: {', '.join(resolution.get('required_resources', []))}")
        output.append("  Actions:")
        for action in resolution.get('actions', []):
            critical = " [CRITICAL]" if action.get('critical') else ""
            output.append(f"    Step {action.get('step')}: {action.get('action')} ({action.get('duration_minutes')} min){critical}")
        if resolution.get('safety_notes'):
            output.append(f"  Safety Notes: {resolution.get('safety_notes')}")
        if resolution.get('follow_up_actions'):
            output.append(f"  Follow-up: {', '.join(resolution.get('follow_up_actions', []))}")
            
        return "\n".join(output)

