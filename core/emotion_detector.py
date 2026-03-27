import cv2
from deepface import DeepFace
import os

class EmotionDetector:
    def __init__(self, custom_model_path=None):
        """
        By default uses DeepFace's built-in FER2013 model. 
        If custom_model_path (.h5) is provided, it loads custom MobileNetV2.
        """
        self.custom_model_path = custom_model_path
        if self.custom_model_path and os.path.exists(self.custom_model_path):
            import tensorflow as tf
            self.model = tf.keras.models.load_model(self.custom_model_path)
            self.labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        else:
            self.model = None

    def detect_emotion(self, face_img):
        """
        Returns a dictionary of emotion probabilities and the dominant emotion.
        """
        if self.model:
            # Custom MobileNetV2 inference
            resized = cv2.resize(face_img, (224, 224))
            normalized = resized / 255.0
            import numpy as np
            expanded = np.expand_dims(normalized, axis=0)
            preds = self.model.predict(expanded)[0]
            emotions = {self.labels[i]: float(preds[i]) for i in range(len(self.labels))}
            dominant = self.labels[np.argmax(preds)]
            return {"emotions": emotions, "dominant": dominant}
        else:
            # DeepFace fallback
            try:
                objs = DeepFace.analyze(img_path=face_img, actions=['emotion'], enforce_detection=False)
                if len(objs) > 0:
                    return {
                        "emotions": objs[0]["emotion"],
                        "dominant": objs[0]["dominant_emotion"]
                    }
            except Exception as e:
                pass
                
        return {"emotions": {"neutral": 100.0}, "dominant": "neutral"}
