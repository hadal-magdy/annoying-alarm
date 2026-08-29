import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles

class PoseDetector:
    def __init__(self, model_path='pose_landmarker.task'):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            output_segmentation_masks=False
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)

    def get_landmarks(self, frame, timestamp_ms):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)
        
        if detection_result.pose_landmarks:
            return detection_result.pose_landmarks[0]
        return None

    def draw_on_frame(self, frame, landmarks):
        if not landmarks:
            return frame

        # Use native Tasks API drawing utilities
        drawing_utils.draw_landmarks(
            image=frame,
            landmark_list=landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
            connection_drawing_spec=drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=4, circle_radius=3)
        )
        return frame