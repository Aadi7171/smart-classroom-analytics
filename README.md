# Smart Classroom Emotion Analytics

A real-time, privacy-preserving AI pipeline for analyzing student engagement in classrooms. This project uses a multimodal approach, fusing facial emotion recognition with postural analysis to output a robust 0-100% engagement score.

## Features
* **Multimodal Engagement Scoring**: Combines facial expressions and body posture.
* **Face Recognition**: Identifies registered students using DeepFace and Facenet embeddings.
* **Real-time Emotion Detection**: Leverages MobileNetV2 trained on the FER2013 dataset to evaluate 7 core emotions.
* **Posture Tracking**: Uses MediaPipe Pose to track shoulder-and-nose alignment to prevent false "unengaged" flags.
* **Edge Processing**: Runs entirely locally via webcam, preserving student privacy.

## Setup & Installation
1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python main.py
   ```
