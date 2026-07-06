# AI Gym Trainer

An intelligent virtual fitness trainer that uses computer vision and machine learning to detect exercise posture, count repetitions, and provide real-time feedback.

## Features

- **Real-time Pose Detection**: Uses YOLOv8 Pose model to track body keypoints
- **Exercise Recognition**: Detects 5 different exercises
  - Bicep Curls
  - Squats
  - Pushups
  - Lunges
  - Jumping Jacks
- **Automatic Rep Counting**: Counts repetitions based on movement cycles
- **Posture Feedback**: Provides real-time corrections for improper form
- **Visual Skeleton Overlay**: Shows detected body joints and connections
- **Voice Feedback**: Audio alerts for posture corrections
- **Workout Dashboard**: Streamlit-based UI with statistics
- **Workout History**: Saves workout data to CSV

## Installation

1. Clone the repository:
```bash
cd "AI gym trainer"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. The YOLOv8 pose model will be downloaded automatically on first run.

## Usage

### Option 1: Command Line Interface

Run the main application:
```bash
python main.py
```

- Select your exercise from the menu
- Press 'q' to quit
- Press 'r' to reset the counter

### Option 2: Streamlit Dashboard

Run the web dashboard:
```bash
streamlit run app.py
```

- Open your browser to the provided URL
- Select exercise from dropdown
- Click "Start Workout"
- View real-time statistics and feedback
- Save workout history

## Project Structure

```
AI_Gym_Trainer/
├── models/                 # YOLOv8 model storage
├── src/
│   ├── pose_detection.py   # Pose detection using YOLOv8
│   ├── angle_calculation.py # Joint angle calculations
│   ├── exercise_detection.py # Exercise recognition
│   └── rep_counter.py      # Repetition counting logic
├── app.py                  # Streamlit dashboard
├── main.py                 # CLI application
├── requirements.txt        # Dependencies
└── README.md              # Documentation
```

## How It Works

1. **Pose Detection**: YOLOv8 detects 17 body keypoints in each frame
2. **Angle Calculation**: Calculates angles between joints using vector geometry
3. **Exercise Detection**: Identifies exercises based on body position and angles
4. **Rep Counting**: Tracks movement cycles using threshold-based logic
5. **Feedback**: Analyzes posture and provides corrections

## Requirements

- Python 3.8+
- Webcam
- Windows/Linux/macOS

## Technologies Used

- **YOLOv8**: State-of-the-art pose estimation
- **OpenCV**: Video capture and processing
- **NumPy**: Numerical computations
- **Streamlit**: Interactive web dashboard
- **pyttsx3**: Text-to-speech for voice feedback

## Tips for Best Results

- Ensure good lighting
- Position yourself fully in frame
- Wear contrasting clothing
- Maintain 6-8 feet distance from camera
- Perform exercises in side view for better detection

## Future Enhancements

- Add more exercises
- Implement workout plans
- Add user authentication
- Create mobile app version
- Add exercise difficulty levels
- Integrate with fitness trackers

## License

MIT License

## Author

Built with ❤️ using Python and AI
