import cv2

class UIOverlay:
    @staticmethod
    def draw_student_info(frame, x, y, w, h, name, emotion, engagement_score):
        """
        Draws a bounding box and an info panel above the face.
        Color implies engagement block: Green(High), Orange(Medium), Red(Low)
        """
        color = (0, 255, 0) if engagement_score > 60 else (0, 165, 255) if engagement_score > 40 else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        panel_y = max(0, y - 60)
        cv2.rectangle(frame, (x, panel_y), (x + w, y), color, cv2.FILLED)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, f"{name}", (x + 5, panel_y + 20), font, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"{emotion.capitalize()} | Eng: {int(engagement_score)}%", (x + 5, panel_y + 45), font, 0.5, (255, 255, 255), 1)

    @staticmethod
    def draw_system_stats(frame, fps):
        cv2.putText(frame, f"FPS: {int(fps)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
