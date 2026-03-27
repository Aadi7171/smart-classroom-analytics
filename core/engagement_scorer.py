class EngagementScorer:
    def __init__(self):
        # Base logical weights for different emotions
        self.emotion_weights = {
            'happy': 0.9,
            'surprise': 0.8,
            'neutral': 0.7,
            'angry': 0.3,
            'sad': 0.2,
            'fear': 0.2,
            'disgust': 0.1
        }

    def calculate(self, emotion_data, posture_score):
        """
        Calculates a 0-100 engagement score based on fused emotion and posture.
        """
        dominant = emotion_data.get("dominant", "neutral")
        emotion_base = self.emotion_weights.get(dominant, 0.5)
        
        # Posture score overrides emotion if extremely bad (distracted)
        # Fusion logic: 60% posture, 40% emotion in a classroom context
        engagement = (posture_score * 0.6) + (emotion_base * 0.4)
        
        score_100 = min(100.0, max(0.0, engagement * 100))
        return score_100
