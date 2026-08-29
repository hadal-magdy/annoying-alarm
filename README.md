# Jumping Jack Alarm — Computer Vision Backend

## The Idea

A regular alarm clock is easy to silence in your sleep — one tap and you're
back under the covers. This project makes that impossible by putting two
computer-vision checks between you and turning the alarm off:

1. **Face Verification** — the alarm only stops for the person who set it.
   Anyone else standing in front of the camera (a sibling, a roommate,
   your own half-asleep hand over the lens) gets rejected.
2. **Physical Proof-of-Wake** — once verified, you have to actually
   perform 5 jumping jacks, tracked live from your body's joint angles,
   before the alarm goes silent. By the time you've done 5 reps, you're
   awake enough that going back to sleep is much less likely.

The backend in this repo is the "brain" behind that idea: it takes camera
frames from a mobile app and answers two questions — *"is this the right
person?"* and *"how many jumping jacks have they done?"* — using two
independent computer-vision pipelines.

## How It Works (Pipeline)

```
 Camera frame (mobile app)
        │
        ▼
 ┌─────────────────────┐        ┌──────────────────────────┐
 │   Face Verification  │  NO    │  Stay on "Verify your    │
 │   (DeepFace + MTCNN) │───────▶│   face" screen, alarm     │
 └──────────┬───────────┘        │   keeps ringing            │
            │ YES                └──────────────────────────┘
            ▼
 ┌─────────────────────┐
 │   Pose Landmarks      │  (MediaPipe Pose Landmarker)
 │   33 body keypoints    │
 └──────────┬───────────┘
            ▼
 ┌─────────────────────┐
 │  Rep Counter           │  tracks shoulder/hip angles,
 │  (angle-based FSM)      │  flips "open" ↔ "closed" state
 └──────────┬───────────┘
            ▼
   reps >= 5 ?  ── YES ──▶  stop_alarm = true → alarm silenced
      │ NO
      ▼
   keep counting, alarm keeps ringing
```

## Module Breakdown

| File | Responsibility |
|---|---|
| `face_matching.py` | Wraps DeepFace's `verify()` with the MTCNN face detector to compare a live camera frame against the registered reference photo. Returns a simple `is_match` boolean. |
| `landmarks.py` | Wraps MediaPipe's `PoseLandmarker` (video-mode). Turns a raw camera frame into 33 body keypoints (`x, y, z` per joint) and can draw the skeleton overlay for debugging. |
| `jumping_jacks.py` | Pure math, no CV — takes the 33 landmarks, pulls out shoulders/wrists/hips/ankles, computes the underarm angle and hip angle for both sides, and runs a small state machine (`open` ↔ `closed`) to count a completed jumping jack each time the body returns to "closed" after being "open". |
| `main.py` | Standalone desktop test harness — runs the whole pipeline against a webcam or a video file with `cv2.imshow`, useful for testing the CV logic in isolation, without the mobile app. |
| `server.py` | FastAPI wrapper exposing the same pipeline as HTTP endpoints for the Flutter mobile app: `/register-face`, `/reset-session`, `/verify-face`, `/process-frame`. |

## Why Two Separate Rep-Counting Functions?

`jumping_jacks.py` ships two counters:

- **`jumping_jacks_counts`** — strict version: requires **both** legs to be
  in the "open" stance angle before it arms the rep (`and` between
  `l_hip`/`r_hip`).
- **`modified_jumping_jacks_counts`** — looser version: only requires
  **either** leg to open (`or` between `l_hip`/`r_hip`). This tolerates
  imperfect form, side-on camera angles, or one leg being partially out
  of frame — which matters a lot when someone is doing this half-asleep
  in front of a propped-up phone. `server.py` and `main.py` both use the
  modified version for exactly this reason.

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Download the pose model

MediaPipe's Pose Landmarker needs a model file that isn't bundled in pip.
Download it and place it next to the other `.py` files:

```bash
curl -L -o pose_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

(There are `lite` / `full` / `heavy` variants — `lite` is fastest and
plenty accurate for this use case; swap in `pose_landmarker_full.task` if
you want more precision at the cost of speed.)

### 3. Add a reference face (for the standalone desktop test only)

`main.py` expects `faces/face.jpeg` to exist as the reference photo. (The
server version instead saves whatever photo the mobile app uploads to
`faces/registered_face.jpg` via `/register-face`, so no manual step is
needed there.)

### 4. Run it

**Desktop test (webcam or a video file), no mobile app needed:**
```bash
python main.py                       # uses your webcam
python main.py --video sample.mp4    # uses a pre-recorded video instead
```
Press `q` to quit. Watch the terminal — `jumping_jacks.py` prints live
angle readings every frame, which is the fastest way to tune the angle
thresholds for your own camera setup.

**API server, for the mobile app:**
```bash
python server.py
```
This starts on `http://0.0.0.0:8000`. `0.0.0.0` (not `127.0.0.1`) matters
— it's what makes the server reachable from your phone over Wi-Fi rather
than only from the same machine.

## API Reference

| Endpoint | Method | Body | Returns |
|---|---|---|---|
| `/register-face` | POST | multipart image file | `{"status": "success"}` |
| `/reset-session` | POST | — | `{"status": "reset_successful"}` — call this once when the alarm fires, to zero out rep count and verification state |
| `/verify-face` | POST | multipart image file | `{"status", "verified": bool}` |
| `/process-frame` | POST | multipart image file | `{"status", "reps": int, "stop_alarm": bool}` |

`/process-frame` will refuse to run (returns an error status) until
`/verify-face` has succeeded at least once since the last `/reset-session`
— the workout phase is gated behind identity verification by design.

## Tuning Notes

- **Angle thresholds** (70°/165° for "open", 45°/150° for "closed" in
  `jumping_jacks.py`) were picked to tolerate a phone propped up
  off-axis rather than a perfectly front-on gym camera. If reps aren't
  registering, watch the printed angle debug line and nudge the
  thresholds toward what you're actually seeing.
- **`enforce_detection=False`** in `face_matching.py` is intentional —
  it stops DeepFace from crashing the request when no face is in frame
  yet (e.g. the very first groggy frame after the alarm fires) instead of
  raising an exception.
- **Detector backend (`mtcnn`)** trades some speed for much better
  accuracy on low-light, half-awake, off-angle faces than the faster
  default backends — worth keeping for this specific use case even
  though it's not the fastest option DeepFace offers.
