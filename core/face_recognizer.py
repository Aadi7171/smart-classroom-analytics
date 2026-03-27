import cv2
from deepface import DeepFace
import os
import numpy as np

class FaceRecognizer:
    def __init__(self, db_path="student_db"):
        self.db_path = db_path
        self.embeddings = {}
        self.model_name = "Facenet"
        
        if not os.path.exists(self.db_path):
            os.makedirs(self.db_path)
            
        self.load_known_faces()

    def load_known_faces(self):
        """Loads and processes known faces from the db_path directory."""
        print(f"Loading known faces from {self.db_path}...")
        for filename in os.listdir(self.db_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                name = os.path.splitext(filename)[0]
                img_path = os.path.join(self.db_path, filename)
                try:
                    # extract embedding
                    objs = DeepFace.represent(img_path=img_path, model_name=self.model_name, enforce_detection=False)
                    if len(objs) > 0:
                        self.embeddings[name] = objs[0]["embedding"]
                        print(f"Registered student: {name}")
                except Exception as e:
                    print(f"Could not load {filename}: {e}")

    def recognize(self, face_img):
        """
        Given a cropped face image (numpy array), return the closest matching student name.
        """
        if not self.embeddings:
            return "Unknown"
            
        try:
            objs = DeepFace.represent(img_path=face_img, model_name=self.model_name, enforce_detection=False)
            if len(objs) == 0:
                return "Unknown"
                
            target_embedding = objs[0]["embedding"]
            target_norm = target_embedding / np.linalg.norm(target_embedding)
            
            best_match = "Unknown"
            min_distance = float('inf')
            
            for name, db_emb in self.embeddings.items():
                db_norm = db_emb / np.linalg.norm(db_emb)
                distance = 1 - np.dot(target_norm, db_norm) # Cosine distance
                
                if distance < min_distance:
                    min_distance = distance
                    best_match = name
                    
            # Facenet cosine distance threshold is typically between 0.35 - 0.40
            if min_distance < 0.4: 
                return best_match
            return "Unknown"
            
        except Exception as e:
            return "Unknown"
