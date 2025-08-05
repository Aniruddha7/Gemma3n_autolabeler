#!/usr/bin/env python3
"""
Production Demo Runner

This script runs the production-ready Gemma 3n Auto Labeler demo
with options for mock mode or real model mode.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def main():
    """Run the production demo with proper path setup."""
    try:
        print("🚀 Starting Production Demo...")
        print("📋 This is the consolidated, production-ready version")
        print()
        
        # Import and run the production demo
        from demos.production_demo import main as demo_main
        demo_main()
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("💡 Make sure you're in the project root directory and all dependencies are installed.")
        print("   Run: pip install -r requirements.txt")
    except Exception as e:
        print(f"❌ Error running production demo: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 