import os
import sys
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Model download
MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

def ensure_model():
    if os.path.exists(MODEL_FILENAME):
        return  # already downloaded, nothing to do

    print(f"Downloading hand landmarker model (~9 MB) ...")
    print(f"Saving to: {os.path.abspath(MODEL_FILENAME)}")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILENAME)
        print("Download complete!\n")
    except Exception as e:
        print(f"\nERROR: Could not download model: {e}")
        print("Try downloading it manually from:")
        print(f"  {MODEL_URL}")
        print(f"and place it next to this script as '{MODEL_FILENAME}'")
        sys.exit(1)


# Finger landmark chains
# [fingertip, DIP joint, PIP joint, MCP joint, wrist]
FINGER_CHAINS = {
    "Thumb":  [4,  3,  2,  1,  0],
    "Index":  [8,  7,  6,  5,  0],
    "Middle": [12, 11, 10, 9,  0],
    "Ring":   [16, 15, 14, 13, 0],
    "Pinky":  [20, 19, 18, 17, 0],
}

JOINT_NAMES = ["DIP", "PIP", "MCP"]   # three joints per finger


# Math
def calc_angle(a, b, c):
    #Return the angle in degrees at point B, formed by the path A → B → C.
    #Uses the dot-product formula so it works for any 2-D points.
    ba = np.array(a) - np.array(b)   # vector from B to A
    bc = np.array(c) - np.array(b)   # vector from B to C
    cos_val = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cos_val = np.clip(cos_val, -1.0, 1.0)
    return np.degrees(np.arccos(cos_val))


# Color mapping
def angle_to_color(angle):
    #Maps joint angle → BGR color:
      #~180° (straight) → green
      #~90°  (half bent) → yellow
      #~0°   (fully bent) → red
    t = np.clip((180 - angle) / 180.0, 0, 1)   # 0 = straight, 1 = fully bent
    if t < 0.5:
        r, g = int(255 * t * 2), 255
    else:
        r, g = 255, int(255 * (1 - (t - 0.5) * 2))
    return (0, g, r)   # OpenCV uses BGR order


#Drawing helpers
def draw_connections(frame, pts):
    # pairs of landmark indices that should be connected
    connections = [
        (0,1),(1,2),(2,3),(3,4),          # thumb
        (0,5),(5,6),(6,7),(7,8),          # index
        (0,9),(9,10),(10,11),(11,12),     # middle
        (0,13),(13,14),(14,15),(15,16),   # ring
        (0,17),(17,18),(18,19),(19,20),   # pinky
        (5,9),(9,13),(13,17),             # palm knuckles
    ]
    for a, b in connections:
        cv2.line(frame, pts[a], pts[b], (180, 180, 180), 1)


def draw_panel(frame, angles_by_finger):
    #Draw info panel in the top-left corner.
    panel_w, panel_h = 310, 210
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (20, 20, 20), -1)
    frame[:panel_h, :panel_w] = cv2.addWeighted(
        frame[:panel_h, :panel_w], 0.25, overlay[:panel_h, :panel_w], 0.75, 0
    )

    cv2.putText(frame, "Joint Angles (degrees)", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1)

    y = 48
    for finger, joints in angles_by_finger.items():
        cv2.putText(frame, finger, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 255), 1)
        x = 90
        for jname, angle in zip(JOINT_NAMES, joints):
            color = angle_to_color(angle)
            cv2.putText(frame, f"{jname}:{angle:5.1f}", (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
            x += 78
        y += 32


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ensure_model()   # download model file if needed

    # Open the webcam (0 = default camera)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open webcam. Check it is connected and not in use.")
        return

    # Set up the MediaPipe hand landmarker
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_FILENAME)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,   # VIDEO mode for live webcam
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    print("Hand Joint Angle Analyzer running.")
    print("Show your hand to the camera. Press Q to quit.\n")

    timestamp_ms = 0   # MediaPipe VIDEO mode needs an increasing timestamp

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: failed to read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)          # mirror
        h, w = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Run hand detection
        timestamp_ms += 33
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        angles_by_finger = {}

        if result.hand_landmarks:
            for hand in result.hand_landmarks:
                # Convert normalised (0.0–1.0) coords to pixel coords
                pts = [
                    (int(lm.x * w), int(lm.y * h))
                    for lm in hand
                ]

                draw_connections(frame, pts)

                # Calculate and draw angle at each joint
                for finger, chain in FINGER_CHAINS.items():
                    joint_angles = []
                    # chain = [tip, DIP, PIP, MCP, wrist]
                    # j=1 gives DIP, j=2 gives PIP, j=3 gives MCP
                    for j in range(1, 4):
                        a = pts[chain[j - 1]]   # distal point
                        b = pts[chain[j]]        # the joint
                        c = pts[chain[j + 1]]    # proximal
                        angle = calc_angle(a, b, c)
                        joint_angles.append(angle)

                        # Draw a colored dot and the angle number at each joint
                        color = angle_to_color(angle)
                        cv2.circle(frame, b, 7, color, -1)
                        cv2.putText(frame, f"{angle:.0f}",
                                    (b[0] + 8, b[1] - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)

                    angles_by_finger[finger] = joint_angles

        # Draw panel if we have data, otherwise show a prompt
        if angles_by_finger:
            draw_panel(frame, angles_by_finger)
        else:
            cv2.putText(frame, "Show your hand to the camera",
                        (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (100, 200, 255), 2)

        # Legend at bottom
        cv2.putText(frame, "Green = straight   Yellow = mid   Red = bent",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (160, 160, 160), 1)

        cv2.imshow("Hand Joint Angle Analyzer", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up
    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == "__main__":
    main()