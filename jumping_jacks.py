import numpy as np

class RepsCounter:
    def __init__(self):
        self.reps = 0
        self.stage = "closed"  # Tracks whole-body movement stage

    def fetch_joints(self, landmarks):
        l_shoulder = np.array([landmarks[11].x, landmarks[11].y])
        l_wrist = np.array([landmarks[15].x, landmarks[15].y])
        l_hip = np.array([landmarks[23].x, landmarks[23].y])
        l_ankle = np.array([landmarks[27].x, landmarks[27].y])

        r_shoulder = np.array([landmarks[12].x, landmarks[12].y])
        r_wrist = np.array([landmarks[16].x, landmarks[16].y])
        r_hip = np.array([landmarks[24].x, landmarks[24].y])
        r_ankle = np.array([landmarks[28].x, landmarks[28].y])

        return {
            "l_shoulder": l_shoulder, "l_wrist": l_wrist, "l_hip": l_hip, "l_ankle": l_ankle,
            "r_shoulder": r_shoulder, "r_wrist": r_wrist, "r_hip": r_hip, "r_ankle": r_ankle,
        }

    def calc_angles(self, landmarks):
        joints = self.fetch_joints(landmarks)
        l_sh, l_wr, l_hp, l_ak, r_sh, r_wr, r_hp, r_ak = joints.values()

        # Underarm Angles
        right_arm = r_wr - r_sh
        right_side = r_hp - r_sh
        r_underarm_angle_deg = np.degrees(
            np.arccos(np.clip(np.dot(right_arm / np.linalg.norm(right_arm), right_side / np.linalg.norm(right_side)), -1.0, 1.0))
        )

        left_arm = l_wr - l_sh
        left_side = l_hp - l_sh
        l_underarm_angle_deg = np.degrees(
            np.arccos(np.clip(np.dot(left_arm / np.linalg.norm(left_arm), left_side / np.linalg.norm(left_side)), -1.0, 1.0))
        )

        # Hip Angles
        right_leg = r_ak - r_hp
        right_side_up = r_sh - r_hp
        r_hip_angle_deg = np.degrees(
            np.arccos(np.clip(np.dot(right_leg / np.linalg.norm(right_leg), right_side_up / np.linalg.norm(right_side_up)), -1.0, 1.0))
        )

        left_leg = l_ak - l_hp
        left_side_up = l_sh - l_hp
        l_hip_angle_deg = np.degrees(
            np.arccos(np.clip(np.dot(left_leg / np.linalg.norm(left_leg), left_side_up / np.linalg.norm(left_side_up)), -1.0, 1.0))
        )

        return l_underarm_angle_deg, r_underarm_angle_deg, l_hip_angle_deg, r_hip_angle_deg

    def jumping_jacks_counts(self, landmarks):
        l_underarm, r_underarm, l_hip, r_hip = self.calc_angles(landmarks)

        # DEBUG TELEMETRY: Watch these numbers in your terminal while you move!
        print(f"Arms: L={l_underarm:.0f}°, R={r_underarm:.0f}° | Legs: L={l_hip:.0f}°, R={r_hip:.0f}° | Stage: {self.stage}")

        # 1. OPEN POSITION: Loosened to > 70° (Arms) and < 165° (Legs)
        if (l_underarm > 70 and r_underarm > 70) and (l_hip < 165 and r_hip < 165):
            self.stage = "open"

        # 2. CLOSED POSITION: Loosened to < 45° (Arms) and > 150° (Legs)
        if (l_underarm < 45 and r_underarm < 45) and (l_hip > 150 and r_hip > 150) and (self.stage == "open"):
            self.stage = "closed"
            self.reps += 1

        return self.reps

    def modified_jumping_jacks_counts(self, landmarks):
        l_underarm, r_underarm, l_hip, r_hip = self.calc_angles(landmarks)

        # DEBUG TELEMETRY: Watch these numbers in your terminal while you move!
        print(f"Arms: L={l_underarm:.0f}°, R={r_underarm:.0f}° | Legs: L={l_hip:.0f}°, R={r_hip:.0f}° | Stage: {self.stage}")

        # 1. OPEN POSITION: Loosened to > 70° (Arms) and < 165° (Legs)
        if (l_underarm > 70 and r_underarm > 70) and (l_hip < 165 or r_hip < 165):
            self.stage = "open"

        # 2. CLOSED POSITION: Loosened to < 45° (Arms) and > 150° (Legs)
        if (l_underarm < 45 and r_underarm < 45) and (l_hip > 150 and r_hip > 150) and (self.stage == "open"):
            self.stage = "closed"
            self.reps += 1

        return self.reps
        