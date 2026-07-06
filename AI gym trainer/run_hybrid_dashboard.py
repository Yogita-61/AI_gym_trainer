"""
run_hybrid_dashboard.py
Launches the Flask workout history dashboard.

Usage:
    python run_hybrid_dashboard.py
Then open: http://localhost:5000
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from hybrid_trainer.dashboard import app

if __name__ == "__main__":
    print("Dashboard running at http://localhost:5000")
    app.run(debug=False, port=5000)
