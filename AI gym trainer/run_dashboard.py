"""
Run the COMPLETE Flask Live AI Gym Trainer Dashboard.
Full workout → live rep counting → history. 
Open http://localhost:5000/workout
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from hybrid_trainer.dashboard import app

if __name__ == "__main__":
    print("🚀 AI Gym Trainer Dashboard running at http://localhost:5000")
    print("   → /workout : Start new session")
    print("   → /live    : Live rep counting")
    print("   → /history : View saved workouts")
    app.run(debug=True, port=5000, threaded=True)
