import cv2
import mediapipe as mp

class PostureAnalyzer:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1, 
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def analyze(self, frame):
        """
        Analyzes full frame for posture (shoulders vs head position).
        Returns a posture score from 0.0 (distracted/slouching) to 1.0 (engaged/upright) 
        and the raw landmarks for drawing.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        posture_score = 0.5 # Default neutral if no pose detected
        
        if not results.pose_landmarks:
            return posture_score, None
            
        landmarks = results.pose_landmarks.landmark
        
        nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        
        min_x = min(left_shoulder.x, right_shoulder.x)
        max_x = max(left_shoulder.x, right_shoulder.x)
        
        # 1. Facing Forward heuristic
        facing_forward = 0.0
        if min_x <= nose.x <= max_x:
            facing_forward = 1.0
        else:
            center_x = (min_x + max_x) / 2
            dist = abs(nose.x - center_x)
            facing_forward = max(0.0, 1.0 - (dist * 2))
            
        # 2. Upright heuristic (nose should be above shoulders)
        shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
        upright = 0.0
        if nose.y < shoulder_y:
            dist_y = shoulder_y - nose.y
            upright = min(1.0, dist_y / 0.15)
            
        # Weighted posture fusion
        posture_score = (facing_forward * 0.6) + (upright * 0.4)
        
        return posture_score, results.pose_landmarks
