# Aircraft MCP AutoGen - Multi-Agent Orchestration System

A fully runnable, platform-independent Python project that demonstrates Model Context Protocol (MCP) principles using Microsoft AutoGen through command-line execution only.

## 🎯 Project Overview

This system demonstrates a multi-agent autonomous pipeline for aircraft telemetry monitoring that:

- **Simulates aircraft telemetry** from 10 sensors across 2 categories
- **Detects anomalies** using ML-based isolation forest
- **Performs category-specific diagnosis** using OpenAI LLMs
- **Generates resolution actions** with step-by-step maintenance recommendations
- **Orchestrates everything** using Microsoft AutoGen

## 🧩 System Architecture

### Telemetry Design

The system monitors **10 sensors** split into 2 major categories:

#### Category A – Engine & Propulsion
- Engine RPM
- Exhaust Gas Temperature (EGT)
- Fuel Flow
- Oil Pressure
- Vibration Level

#### Category B – Aircraft Systems
- Hydraulic Pressure
- Cabin Pressure
- Electrical Bus Voltage
- Brake Temperature
- Control Surface Actuator Load

### Agent Responsibilities

#### `telemetry_agent.py`
- Generates 10 sensor telemetry data
- Groups data into `engine_data` and `system_data`
- Injects anomalies periodically
- Sends telemetry to Orchestrator

#### `anomaly_agent.py`
- Uses ML model (`ml_model.py`) for anomaly detection
- Confirms anomalies and determines affected category
- Routes data to correct Diagnosis Agent

#### `diagnosis_engine_agent.py`
- Handles Engine & Propulsion anomalies
- Uses OpenAI LLM to determine:
  - Root cause
  - Severity (LOW/MEDIUM/HIGH/CRITICAL)
  - Time-to-failure

#### `diagnosis_systems_agent.py`
- Handles Aircraft Systems anomalies
- Uses OpenAI LLM with same output structure as engine diagnosis

#### `resolution_engine_agent.py`
- Generates corrective actions for engine issues
- Outputs step-by-step maintenance recommendations
- Uses JSON structured output

#### `resolution_systems_agent.py`
- Generates corrective actions for systems issues
- Uses JSON structured output

#### `ml_model.py`
- Implements ML anomaly detection (Isolation Forest)
- Acts as a tool callable by agents
- Exposes `detect_anomaly(sensor_vector) -> score`

#### `shared_memory.py`
- Implements MCP-style shared context
- Central state storage for:
  - Telemetry
  - Anomaly results
  - Diagnosis outputs
  - Resolution actions

#### `orchestrator.py`
- **Contains MOST of the Microsoft AutoGen logic**
- Defines AutoGen agents
- Manages agent-to-agent communication
- Maintains shared memory
- Decides which agents trigger next
- Enforces MCP concepts:
  - Shared memory
  - Tool usage
  - Structured message passing

#### `main.py`
- Entry point
- Loads OpenAI API key
- Initializes agents
- Runs telemetry loop (5–10 cycles)
- Prints full pipeline execution to CLI

## 🔄 Execution Flow

```
TelemetryAgent → AnomalyAgent
        ↓
 Engine Diagnosis Agent OR Systems Diagnosis Agent
        ↓
 Engine Resolution Agent OR Systems Resolution Agent
```

### Example CLI Output

```
[TelemetryAgent] Cycle 1 - 2024-01-15T10:30:00
  Engine & Propulsion:
    engine_rpm: 2450.23
    egt: 725.45
    ...
  ⚠️  ANOMALY INJECTED

[AnomalyAgent] ⚠️  ANOMALY DETECTED (score=0.94)
  Category: ENGINE
  Affected Sensors: egt, fuel_flow
  Routing to: diagnosis_engine_agent

[DiagnosisEngineAgent] Engine Anomaly Diagnosis
  Root Cause: Compressor inefficiency detected
  Severity: HIGH
  Time-to-Failure: 12 hours
  Confidence: 85%

[ResolutionEngineAgent] Engine Resolution Plan
  Priority: HIGH
  Estimated Repair Time: 4 hours
  Actions:
    Step 1: Inspect compressor blades within 3 hours (60 min) ⚠️ CRITICAL
    ...
```

## 🔧 Environment Setup

### Prerequisites

- Python 3.8 or higher
- OpenAI API key

### Installation

1. **Create virtual environment:**

   ```bash
   python -m venv venv
   ```

2. **Activate virtual environment:**

   **Windows:**
   ```bash
   venv\Scripts\activate
   ```

   **Linux/macOS:**
   ```bash
   source venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set OpenAI API key:**

   **Windows:**
   ```bash
   set OPENAI_API_KEY=your_key_here
   ```

   **Linux/macOS:**
   ```bash
   export OPENAI_API_KEY=your_key_here
   ```

## 🚀 Running the System

### Basic Execution

```bash
python main.py
```

This will run 7 cycles by default.

### Custom Cycle Count

```bash
python main.py 10
```

This will run 10 cycles (range: 1-20 recommended).

## 📘 MCP Principles Demonstrated

This project demonstrates Model Context Protocol (MCP) principles through:

1. **Shared Memory**: Centralized state storage accessible by all agents
2. **Tool Usage**: ML model exposed as callable tool for agents
3. **Structured Message Passing**: JSON-based communication between agents
4. **Agent Orchestration**: AutoGen manages agent-to-agent communication
5. **Context Preservation**: Full pipeline context maintained throughout execution

## 🤖 AutoGen Role in Orchestration

Microsoft AutoGen is used to:

- Define agent roles and responsibilities
- Manage agent-to-agent communication
- Coordinate the execution pipeline
- Handle function calling between agents
- Maintain conversation context

The `orchestrator.py` file contains the majority of AutoGen-specific logic, demonstrating how to structure a multi-agent system using AutoGen's `ConversableAgent` framework.

## 💼 Business Benefits

### Reduced AOG (Aircraft On Ground)
- Early anomaly detection prevents unexpected failures
- Predictive maintenance reduces unplanned downtime

### Predictive Maintenance
- ML-based anomaly detection identifies issues before failure
- Time-to-failure estimates enable proactive scheduling

### Faster Diagnosis
- Automated diagnosis using LLMs reduces manual analysis time
- Category-specific agents provide focused expertise

### Cost Reduction
- Preventative maintenance is cheaper than reactive repairs
- Optimized maintenance scheduling reduces labor costs

### Safety Improvements
- Continuous monitoring of critical systems
- Early warning system for potential safety issues

## 📁 File Structure

```
aircraft_mcp_autogen/
│
├── main.py                      # Entry point
├── orchestrator.py              # AutoGen orchestration logic
│
├── telemetry_agent.py           # Telemetry generation
├── anomaly_agent.py             # Anomaly detection
│
├── diagnosis_engine_agent.py    # Engine diagnosis
├── diagnosis_systems_agent.py  # Systems diagnosis
│
├── resolution_engine_agent.py   # Engine resolution
├── resolution_systems_agent.py # Systems resolution
│
├── ml_model.py                  # ML anomaly detection
├── shared_memory.py             # MCP shared context
│
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## 🔑 API Requirements

- **OpenAI API Key**: Required for LLM-based diagnosis and resolution agents
- **Model**: Uses `gpt-4o-mini` for cost-effective operation
- **No other LLM providers**: System is designed exclusively for OpenAI

## 🛠️ Troubleshooting

### API Key Issues
- Ensure `OPENAI_API_KEY` environment variable is set
- Verify the API key is valid and has sufficient credits

### Import Errors
- Ensure virtual environment is activated
- Run `pip install -r requirements.txt` again

### ML Model Issues
- The model auto-trains on first run with generated data
- If issues occur, the system falls back to threshold-based detection

## 📝 License

This project is provided as-is for demonstration purposes.

## 🤝 Contributing

This is a demonstration project. For production use, consider:
- Adding comprehensive error handling
- Implementing logging system
- Adding unit tests
- Enhancing ML model with real training data
- Adding configuration file support

---

**Built with Microsoft AutoGen and OpenAI**

