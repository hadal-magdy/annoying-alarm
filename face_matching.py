from deepface import DeepFace

class FaceMatching:
    def __init__(self, img1, img2_path):
        # Pass the numpy array (img1) and the target image path
        result = DeepFace.verify(
            img1_path=img1, 
            img2_path=img2_path,
            detector_backend="mtcnn",
            enforce_detection=False # Prevents crashes if no face is in frame yet
        )
        # Store as an attribute rather than returning
        self.is_match = result.get("verified", False)