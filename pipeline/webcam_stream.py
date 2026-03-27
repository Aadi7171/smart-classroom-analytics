import cv2
import time
from core.face_recognizer import FaceRecognizer
from core.emotion_detector import EmotionDetector
from core.posture_analyzer import PostureAnalyzer
from core.engagement_scorer import EngagementScorer
from ui.overlay import UIOverlay

class StreamPipeline:
    def __init__(self):
        self.face_recognizer = FaceRecognizer()
        self.emotion_detector = EmotionDetector()
        self.posture_analyzer = PostureAnalyzer()
        self.scorer = EngagementScorer()
        
        # Fast real-time face tracking via Haar Cascade avoids FPS drops
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def run(self):
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        print("Starting Smart Classroom Stream. Press 'q' to quit.")
        prev_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                current_time = time.time()
                fps = 1 / (current_time - prev_time) if current_time > prev_time else 0
                prev_time = current_time
                
                # 1. Posture Analysis (Full frame)
                posture_score, _ = self.posture_analyzer.analyze(frame)
                
                # 2. Fast Face Detection
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
                
                for (x, y, w, h) in faces:
                    pad = int(h * 0.1)
                    y1, y2 = max(0, y-pad), min(frame.shape[0], y+h+pad)
                    x1, x2 = max(0, x-pad), min(frame.shape[1], x+w+pad)
                    face_crop = frame[y1:y2, x1:x2]
                    
                    if face_crop.size == 0:
                        continue
                        
                    # 3. Recognition & Emotion (Inference)
                    # NOTE FOR SCALABILITY: If FPS drops extremely low due to CPU limits, 
                    # these inferences should be moved to an async worker thread and run every N frames.
                    name = self.face_recognizer.recognize(face_crop)
                    emotion_data = self.emotion_detector.detect_emotion(face_crop)
                    
                    # 4. Multimodal Scoring
                    engagement = self.scorer.calculate(emotion_data, posture_score)
                    
                    # 5. UI Draw
                    UIOverlay.draw_student_info(
                        frame, x, y, w, h,
                        name=name,
                        emotion=emotion_data.get("dominant", "neutral"),
                        engagement_score=engagement
                    )
                
                UIOverlay.draw_system_stats(frame, fps)
                cv2.imshow('Smart Classroom', frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
