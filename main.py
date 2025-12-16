"""
Main Entry Point
Loads OpenAI API key, initializes agents, and runs telemetry loop
"""
import os
import sys
from orchestrator import Orchestrator


def main():
    """Main entry point for the aircraft MCP AutoGen system"""
    
    # Check for OpenAI API key
    api_key = "sk-proj---" #os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("=" * 80)
        print("ERROR: OPENAI_API_KEY environment variable not set")
        print("=" * 80)
        print("\nPlease set your OpenAI API key:")
        print("  Windows: set OPENAI_API_KEY=your_key_here")
        print("  Linux/macOS: export OPENAI_API_KEY=your_key_here")
        print("\nOr set it in your environment before running this script.")
        sys.exit(1)
    
    print("=" * 80)
    print("AIRCRAFT MCP AUTOGEN SYSTEM")
    print("Multi-Agent Orchestration for Aircraft Telemetry Monitoring")
    print("=" * 80)
    print()
    print("Initializing system...")
    print("  - Loading shared memory...")
    print("  - Initializing ML model...")
    print("  - Creating AutoGen agents...")
    print("  - Setting up orchestration pipeline...")
    print()
    
    try:
        # Initialize orchestrator
        orchestrator = Orchestrator(api_key=api_key)
        
        print("[OK] System initialized successfully")
        print()
        
        # Run pipeline with 5-10 cycles (default 7)
        num_cycles = 7
        if len(sys.argv) > 1:
            try:
                num_cycles = int(sys.argv[1])
                if num_cycles < 1 or num_cycles > 20:
                    print(f"Warning: Cycle count {num_cycles} is outside recommended range (1-20)")
                    print("Using default: 7 cycles")
                    num_cycles = 7
            except ValueError:
                print(f"Warning: Invalid cycle count '{sys.argv[1]}', using default: 7")
                num_cycles = 7
        
        print(f"Starting pipeline execution with {num_cycles} cycles...")
        print()
        
        # Execute the pipeline
        orchestrator.execute_pipeline(num_cycles=num_cycles)
        
        print()
        print("=" * 80)
        print("EXECUTION COMPLETE")
        print("=" * 80)
        
    except KeyboardInterrupt:
        print("\n\nExecution interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

