"""
Recognises all 26 letters (A–Z) using geometric rules on MediaPipe landmarks
Confidence bar — only shows a letter once it reaches 55%+ of recent frames
"""

import os, sys, urllib.request, collections, math
import cv2, numpy as np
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
        return
    print("Downloading hand landmarker model (~9 MB) ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILENAME)
        print("Download complete!\n")
    except Exception as e:
        print(f"ERROR: {e}\nDownload manually from:\n  {MODEL_URL}")
        sys.exit(1)


# Geometry helpers
def dist(a, b):
    #Euclidean distance between two landmarks (using x,y normalised coords).
    return math.hypot(a.x - b.x, a.y - b.y)

def finger_up(lms, tip, pip):
    #True if fingertip is above (smaller y) its PIP joint — finger extended.
    return lms[tip].y < lms[pip].y

def finger_curled(lms, tip, mcp):
    #True if fingertip is below (larger y) the MCP knuckle — finger curled
    return lms[tip].y > lms[mcp].y

def thumb_up(lms):
    #True if thumb tip is clearly to the left or right of thumb MCP (extended).
    return abs(lms[4].x - lms[2].x) > 0.04

def thumb_across(lms):
    #True if the thumb tip is tucked ACROSS the palm (x near or past index MCP).
    #Used to distinguish A (thumb beside fist) from S (thumb over fingers).
    # In a mirrored image (right hand): thumb tip x should be close to index MCP x
    return abs(lms[4].x - lms[5].x) < 0.07

def pinch(lms, a, b, threshold=0.06):
    #True if landmarks a and b are closer than threshold (pinching).
    return dist(lms[a], lms[b]) < threshold

def all_fingers_up(lms):
    tips_pips = [(8,6),(12,10),(16,14),(20,18)]
    return all(finger_up(lms, t, p) for t, p in tips_pips)

def all_fingers_curled(lms):
    tips_mcps = [(8,5),(12,9),(16,13),(20,17)]
    return all(finger_curled(lms, t, m) for t, m in tips_mcps)

def count_up(lms):
    tips_pips = [(8,6),(12,10),(16,14),(20,18)]
    return sum(1 for t, p in tips_pips if finger_up(lms, t, p))


# ASL classifier

def classify(lms):
    #Apply geometric rules to MediaPipe hand landmarks and return (letter, hint).
    #Returns ('?', hint) if no letter matches confidently.
    i_up  = finger_up(lms, 8,  6)
    m_up  = finger_up(lms, 12, 10)
    r_up  = finger_up(lms, 16, 14)
    p_up  = finger_up(lms, 20, 18)
    t_up  = thumb_up(lms)

    i_curl = finger_curled(lms, 8,  5)
    m_curl = finger_curled(lms, 12, 9)
    r_curl = finger_curled(lms, 16, 13)
    p_curl = finger_curled(lms, 20, 17)

    # A
    if i_curl and m_curl and r_curl and p_curl and not thumb_across(lms):
        return 'A', "Make a fist, thumb rests beside fingers"

    # B
    if i_up and m_up and r_up and p_up and not t_up:
        return 'B', "Four fingers straight up, thumb tucked in"

    # C
    # Index and thumb form a C — tip-to-tip gap moderate, fingers semi-curled
    gap = dist(lms[4], lms[8])
    if 0.08 < gap < 0.18 and not i_up and not m_up:
        return 'C', "Curve hand like holding a ball"

    # D
    if i_up and m_curl and r_curl and p_curl and pinch(lms, 4, 12, 0.09):
        return 'D', "Index up, other fingers touch thumb"

    # E
    if i_curl and m_curl and r_curl and p_curl and thumb_across(lms):
        return 'E', "All fingers curled, thumb tucked under"

    # F
    if pinch(lms, 4, 8, 0.07) and m_up and r_up and p_up:
        return 'F', "Pinch index+thumb, other fingers up"

    # G
    # Index up, others curled, thumb extended horizontally
    if i_up and m_curl and r_curl and p_curl and t_up:
        # G vs L: in G thumb is more horizontal (x-spread), index points forward
        thumb_horiz = abs(lms[4].x - lms[3].x) > abs(lms[4].y - lms[3].y)
        if thumb_horiz:
            return 'G', "Index points to side, thumb parallel"

    # H
    if i_up and m_up and r_curl and p_curl and not t_up:
        # H vs V: in H fingers are horizontal (similar y), V they point up
        horiz = abs(lms[8].y - lms[12].y) < 0.04
        if horiz:
            return 'H', "Index and middle point sideways together"

    # I
    if p_up and i_curl and m_curl and r_curl and not t_up:
        return 'I', "Only pinky finger up"

    # J: same as I but needs motion (approximate)
    # We detect the I shape and flag J as needing motion
    if p_up and i_curl and m_curl and r_curl and t_up:
        return 'J', "Hold I shape and trace a J in the air"

    # K
    if i_up and m_up and r_curl and p_curl and t_up:
        return 'K', "Index and middle up, thumb between them"

    # L
    if i_up and not m_up and not r_up and not p_up and t_up:
        return 'L', "Index up, thumb out — make an L shape"

    # M: three fingers over thumb (fist variant)
    # Index + middle + ring curled over tucked thumb
    if i_curl and m_curl and r_curl and p_curl:
        # M vs A/E: thumb is tucked UNDER the first three fingers
        thumb_under = lms[4].y > lms[6].y  # thumb tip below index pip
        if thumb_under and lms[4].x > lms[8].x:
            return 'M', "Three fingers folded over tucked thumb"

    #N
    if i_curl and m_curl and r_curl and p_curl:
        thumb_under_two = lms[4].y > lms[6].y and lms[4].x < lms[8].x
        if thumb_under_two:
            return 'N', "Two fingers folded over tucked thumb"

    # O
    o_gap = dist(lms[4], lms[8])
    if 0.03 < o_gap < 0.09 and not i_up and not m_up:
        return 'O', "All fingers and thumb make an O circle"

    # P
    if lms[8].y > lms[6].y + 0.02 and t_up and m_curl and r_curl:
        return 'P', "Index points down, thumb extended out"

    # Q
    if lms[8].y > lms[6].y + 0.02 and lms[4].y > lms[3].y and m_curl and r_curl and p_curl:
        return 'Q', "Index and thumb point downward"

    # R
    if i_up and m_up and r_curl and p_curl and not t_up:
        # R: fingers cross (index tip x close to middle tip x)
        crossed = abs(lms[8].x - lms[12].x) < 0.03
        if crossed:
            return 'R', "Cross index and middle fingers"

    # S
    if i_curl and m_curl and r_curl and p_curl and thumb_across(lms):
        return 'S', "Fist with thumb wrapped over fingers"

    # T
    if i_curl and m_curl and r_curl and p_curl:
        thumb_between = lms[5].x < lms[4].x < lms[9].x or lms[9].x < lms[4].x < lms[5].x
        if thumb_between:
            return 'T', "Thumb tucked between index and middle"

    # U
    if i_up and m_up and r_curl and p_curl and not t_up:
        parallel = abs(lms[8].x - lms[12].x) < 0.05
        if parallel:
            return 'U', "Index and middle up, held together"

    # V
    if i_up and m_up and r_curl and p_curl and not t_up:
        spread = abs(lms[8].x - lms[12].x) >= 0.05
        if spread:
            return 'V', "Index and middle up, spread apart (peace)"

    # W
    if i_up and m_up and r_up and not p_up and not t_up:
        return 'W', "Index, middle, ring up — spread out"

    # X
    x_hook = lms[8].y > lms[6].y and lms[8].y < lms[5].y
    if x_hook and m_curl and r_curl and p_curl:
        return 'X', "Hook index finger, others curled"

    # Y
    if p_up and t_up and i_curl and m_curl and r_curl:
        return 'Y', "Thumb and pinky out — shaka sign"

    # Z: index points, needs motion (approximate)
    if i_up and m_curl and r_curl and p_curl and not t_up:
        return 'Z*', "Hold index up and trace a Z in the air"

    return '?', "No letter recognised — try adjusting hand angle"


#ASL reference grid
ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def draw_reference_grid(frame, detected_letter):
    #Draw a 7×4 grid of letters in the top-right corner. The currently detected letter is highlighted.
    cell_w, cell_h = 36, 30
    cols = 7
    grid_x = frame.shape[1] - (cell_w * cols) - 10
    grid_y = 10

    for i, letter in enumerate(ALPHABET):
        col = i % cols
        row = i // cols
        x1 = grid_x + col * cell_w
        y1 = grid_y + row * cell_h
        x2 = x1 + cell_w - 2
        y2 = y1 + cell_h - 2

        # Highlight the detected letter
        match = (letter == detected_letter or
                 (detected_letter == 'Z*' and letter == 'Z'))
        bg = (60, 140, 60) if match else (30, 30, 30)
        cv2.rectangle(frame, (x1, y1), (x2, y2), bg, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 70, 70), 1)

        txt_color = (255, 255, 255) if match else (160, 160, 160)
        cv2.putText(frame, letter, (x1 + 8, y2 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt_color, 1)


# ── Confidence bar ────────────────────────────────────────────────────────────
def draw_confidence_bar(frame, ratio, letter, color=(60, 200, 100)):
    bx, by = 10, frame.shape[0] - 80
    bw, bh = 280, 22
    THRESHOLD = 0.55

    # Background track
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (40, 40, 40), -1)
    # Fill
    fill_w = int(bw * ratio)
    bar_color = color if ratio >= THRESHOLD else (80, 80, 160)
    cv2.rectangle(frame, (bx, by), (bx + fill_w, by + bh), bar_color, -1)
    # Threshold marker
    thresh_x = bx + int(bw * THRESHOLD)
    cv2.line(frame, (thresh_x, by - 2), (thresh_x, by + bh + 2), (220, 220, 80), 2)
    # Border
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (90, 90, 90), 1)

    label = f"Confidence: {int(ratio * 100)}%  (need 55%+)"
    cv2.putText(frame, label, (bx, by - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (170, 170, 170), 1)

    if ratio >= THRESHOLD:
        disp = letter if letter != 'Z*' else 'Z (motion needed)'
        cv2.putText(frame, disp, (bx + bw + 14, by + bh - 2),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2)


# Hand skeleton
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

def draw_skeleton(frame, pts):
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (100, 100, 100), 1)
    for i, pt in enumerate(pts):
        is_tip = i in (4, 8, 12, 16, 20)
        cv2.circle(frame, pt, 5 if is_tip else 3,
                   (0, 220, 120) if is_tip else (160, 160, 160), -1)


# Main
WINDOW_SIZE  = 20    # how many recent frames to average for confidence
THRESHOLD    = 0.55  # fraction needed to confirm a letter

def main():
    ensure_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open webcam.")
        return

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_FILENAME)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    # Sliding window of recent letter detections for smoothing
    recent = collections.deque(maxlen=WINDOW_SIZE)

    timestamp_ms    = 0
    confirmed_letter = '?'
    hint_text        = "Show your hand to the camera"
    screenshot_count = 0

    print("ASL Interpreter running.")
    print("Keys: s=screenshot  q/ESC=quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        # Detection
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms += 33
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        raw_letter = '?'
        raw_hint   = "No hand detected"

        if result.hand_landmarks:
            lms = result.hand_landmarks[0]
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]

            draw_skeleton(frame, pts)

            raw_letter, raw_hint = classify(lms)

        #Confidence smoothing
        recent.append(raw_letter)

        if len(recent) == WINDOW_SIZE:
            # Find the most common letter in the window
            counts = collections.Counter(recent)
            best_letter, best_count = counts.most_common(1)[0]
            ratio = best_count / WINDOW_SIZE

            if ratio >= THRESHOLD and best_letter != '?':
                confirmed_letter = best_letter
                hint_text        = raw_hint
            else:
                confirmed_letter = '?'
                hint_text        = raw_hint if raw_letter != '?' else "Hold still..."
        else:
            ratio = 0.0

        # UI
        # Dark banner at bottom for text
        cv2.rectangle(frame, (0, h - 95), (w, h), (20, 20, 20), -1)

        # Hint text
        cv2.putText(frame, hint_text, (10, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 170, 170), 1)

        draw_confidence_bar(frame, ratio, confirmed_letter)
        draw_reference_grid(frame, confirmed_letter)

        # Top-left label
        cv2.putText(frame, "ASL Interpreter", (10, 28),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(frame, "s=screenshot  q=quit", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 110, 110), 1)

        cv2.imshow("ASL Interpreter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            fname = f"asl_screenshot_{screenshot_count:03d}.png"
            cv2.imwrite(fname, frame)
            screenshot_count += 1
            print(f"Screenshot saved: {fname}")

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Closed.")

if __name__ == "__main__":
    main()