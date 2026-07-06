"""
run_hybrid.py
Entry point for the Hybrid AI Gym Trainer.

Usage:
    python run_hybrid.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from hybrid_trainer.main import collect_user_info, run

if __name__ == "__main__":
    user, target_reps = collect_user_info()
    run(user, target_reps)
