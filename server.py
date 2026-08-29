import os
import shutil
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File

from landmarks import PoseDetector
from jumping_jacks import RepsCounter
from face_matching import FaceMatching

app = FastAPI()

# تأكد من وجود مجلد الوجوه عند تشغيل السيرفر
os.makedirs("faces", exist_ok=True)

# تهيئة أدوات الذكاء الاصطناعي
detector = PoseDetector('pose_landmarker.task')
counter = RepsCounter()

# متغيرات لحفظ حالة الجلسة الحالية
session_state = {
    "is_verified": False,
    "frame_count": 0,
    "fps": 30
}

def bytes_to_cv2_image(image_bytes: bytes):
    """تحويل الصورة المستقبلة من الموبايل إلى تنسيق OpenCV"""
    nparr = np.frombuffer(image_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

@app.post("/register-face")
async def register_face(file: UploadFile = File(...)):
    """حفظ صورة المستخدم كمرجع للمطابقة لاحقاً"""
    file_location = "faces/registered_face.jpg"

    with open(file_location, "wb+") as file_object:
        shutil.copyfileobj(file.file, file_object)

    return {"status": "success", "message": "Face registered successfully!"}

@app.post("/reset-session")
def reset_session():
    """إعادة تصفير العداد والجلسة عند رنين المنبه من جديد"""
    global counter
    counter = RepsCounter()
    session_state["is_verified"] = False
    session_state["frame_count"] = 0
    return {"status": "reset_successful"}

@app.post("/verify-face")
async def verify_face(file: UploadFile = File(...)):
    """التحقق من هوية المستخدم قبل بدء التمرين"""
    target_face = "faces/registered_face.jpg"

    # التأكد من وجود صورة مسجلة مسبقاً
    if not os.path.exists(target_face):
        return {"status": "error", "message": "No registered face found. Please register first."}

    contents = await file.read()
    frame = bytes_to_cv2_image(contents)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # استخدام الصورة المحفوظة في المطابقة
    matcher = FaceMatching(rgb_frame, target_face)

    if matcher.is_match:
        session_state["is_verified"] = True
        return {"status": "success", "verified": True, "message": "Access Granted"}

    return {"status": "failed", "verified": False, "message": "Wrong Person"}

@app.post("/process-frame")
async def process_frame(file: UploadFile = File(...)):
    """حساب التكرارات أثناء التمرين"""
    # إذا كان الـ Safe Unlock مفعلًا ولم يتم التحقق، نرفض معالجة التمرين
    if not session_state["is_verified"]:
        return {"status": "error", "message": "Face not verified yet"}

    contents = await file.read()
    frame = bytes_to_cv2_image(contents)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # حساب الـ timestamp المطلوبة لـ MediaPipe
    timestamp_ms = int((session_state["frame_count"] / session_state["fps"]) * 1000)
    session_state["frame_count"] += 1

    landmarks = detector.get_landmarks(rgb_frame, timestamp_ms)

    reps = counter.reps
    if landmarks:
        reps = counter.modified_jumping_jacks_counts(landmarks)

    stop_alarm = reps >= 5

    return {
        "status": "success",
        "reps": reps,
        "stop_alarm": stop_alarm
    }

if __name__ == "__main__":
    import uvicorn
    # host="0.0.0.0" makes the server reachable from your phone over the
    # local network, not just from this same computer.
    uvicorn.run(app, host="0.0.0.0", port=8000)