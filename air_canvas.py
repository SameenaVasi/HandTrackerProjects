"""
Controls:
  - Index finger UP only       → Draw mode  (fingertip paints)
  - Index + Middle UP          → Erase mode (hover erases a circle)
  - Index + Middle + Ring UP   → Clear all
  - Hold index over color bar  → Pick that color
  - Press 'c'                  → Clear canvas
  - Press 's'                  → Save canvas as PNG
  - Press 'q' or ESC           → Quit
"""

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
        return
    print("Downloading hand landmarker model (~9 MB) ...")
    print(f"Saving to: {os.path.abspath(MODEL_FILENAME)}")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILENAME)
        print("Download complete!\n")
    except Exception as e:
        print(f"\nERROR: Could not download model: {e}")
        print(f"Download manually from:\n  {MODEL_URL}")
        print(f"and place it next to this script as '{MODEL_FILENAME}'")
        sys.exit(1)


#Color palette
# Each entry: (name, BGR color)
COLORS = [
    ("Red",    (0,   0,   220)),
    ("Orange", (0,   140, 255)),
    ("Yellow", (0,   220, 220)),
    ("Green",  (0,   200, 60)),
    ("Cyan",   (220, 200, 0)),
    ("Blue",   (220, 80,  0)),
    ("Purple", (180, 0,   180)),
    ("White",  (255, 255, 255)),
]

#Layout constants
PALETTE_H     = 70          # height of the color bar at the top
SWATCH_MARGIN = 8           # gap between swatches
BRUSH_SIZE    = 8           # default drawing radius
ERASER_SIZE   = 40          # eraser radius


# Finger state helpers
def finger_is_up(landmarks, tip_idx, pip_idx):
    #Returns True if the finger whose tip is tip_idx is extended upward.
    #We compare y coordinates: tip above PIP joint = finger up.
    return landmarks[tip_idx].y < landmarks[pip_idx].y

def get_mode(landmarks):
    """
    Returns the current mode based on which fingers are raised:
      'draw'  — index only
      'erase' — index + middle
      'clear' — index + middle + ring
      'idle'  — anything else (fist, pointing away, etc.)
    """
    index_up = finger_is_up(landmarks, tip_idx=8,  pip_idx=6)
    middle_up = finger_is_up(landmarks, tip_idx=12, pip_idx=10)
    ring_up   = finger_is_up(landmarks, tip_idx=16, pip_idx=14)

    if index_up and middle_up and ring_up:
        return "clear"
    elif index_up and middle_up:
        return "erase"
    elif index_up:
        return "draw"
    else:
        return "idle"


# Palette drawing
def build_swatch_rects(frame_w):
    n = len(COLORS)
    total_margin = SWATCH_MARGIN * (n + 1)
    swatch_w = (frame_w - total_margin) // n
    rects = []
    for i in range(n):
        x1 = SWATCH_MARGIN + i * (swatch_w + SWATCH_MARGIN)
        y1 = SWATCH_MARGIN
        x2 = x1 + swatch_w
        y2 = PALETTE_H - SWATCH_MARGIN
        rects.append((x1, y1, x2, y2))
    return rects


def draw_palette(frame, swatch_rects, active_idx):
    #Draw the color bar at the top of the frame
    # Dark background bar
    cv2.rectangle(frame, (0, 0), (frame.shape[1], PALETTE_H),
                  (30, 30, 30), -1)

    for i, ((x1, y1, x2, y2), (name, bgr)) in enumerate(zip(swatch_rects, COLORS)):
        cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, -1)

        if i == active_idx:
            cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3),
                          (255, 255, 255), 2)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)

    # Mode label on the right
    mode_text = "Hover finger over color to select"
    cv2.putText(frame, mode_text, (10, PALETTE_H + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)


def point_in_swatch(x, y, swatch_rects):
    for i, (x1, y1, x2, y2) in enumerate(swatch_rects):
        if x1 <= x <= x2 and y1 <= y <= y2:
            return i
    return -1


# Mode overlay
def draw_mode_indicator(frame, mode, color_bgr, color_name):
    #Show current mode and selected color in the bottom-left corner.
    h = frame.shape[0]
    labels = {
        "draw":  f"Drawing  |  {color_name}",
        "erase": "Erasing",
        "clear": "Clearing...",
        "idle":  "Idle  (raise index finger to draw)",
    }
    text = labels.get(mode, "")
    dot_colors = {
        "draw":  color_bgr,
        "erase": (60, 60, 60),
        "clear": (0, 0, 200),
        "idle":  (100, 100, 100),
    }
    dot_color = dot_colors.get(mode, (200, 200, 200))

    cv2.circle(frame, (18, h - 20), 9, dot_color, -1)
    cv2.putText(frame, text, (32, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)


def draw_help(frame):
    h, w = frame.shape[:2]
    hints = ["c: clear", "s: save", "q: quit"]
    for i, hint in enumerate(reversed(hints)):
        y = h - 14 - i * 20
        cv2.putText(frame, hint, (w - 90, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)

def main():
    ensure_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open webcam.")
        return

    ret, test_frame = cap.read()
    if not ret:
        print("Error: cannot read from webcam.")
        return

    frame_h, frame_w = test_frame.shape[:2]

    # Canvas is a transparent layer on top of the video feed.
    # black pixels are treated as transparent.
    canvas = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

    swatch_rects = build_swatch_rects(frame_w)

    # State
    active_color_idx = 0                        # index into COLORS list
    prev_point       = None                     # last drawn point (for smooth lines)
    timestamp_ms     = 0
    clear_triggered  = False                    # debounce for the "all three up" gesture

    # MediaPipe landmarker setup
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

    print("Air Canvas running.")
    print("Controls: index=draw | index+middle=erase | +ring=clear")
    print("Keys: c=clear  s=save  q=quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_h, frame_w = frame.shape[:2]

        # Hand detection
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms += 33
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        mode = "idle"
        index_tip_px = None     # pixel coord of index fingertip

        if result.hand_landmarks:
            lms = result.hand_landmarks[0]   # first detected hand

            # Convert normalised coords → pixel coords
            pts_px = [(int(lm.x * frame_w), int(lm.y * frame_h)) for lm in lms]
            index_tip_px = pts_px[8]          # landmark 8 = index fingertip

            mode = get_mode(lms)

            # Color selection: hover index tip over a swatch
            ix, iy = index_tip_px
            if iy < PALETTE_H:                # fingertip is in the palette bar
                hit = point_in_swatch(ix, iy, swatch_rects)
                if hit >= 0:
                    active_color_idx = hit
                    prev_point = None          # don't connect lines across color change

            #Drawing / erasing
            elif mode == "draw":
                color_bgr = COLORS[active_color_idx][1]
                if prev_point is not None:
                    cv2.line(canvas, prev_point, index_tip_px, color_bgr,
                             BRUSH_SIZE * 2)
                prev_point = index_tip_px

            elif mode == "erase":
                # Paint a black circle on the canvas (black = transparent)
                cv2.circle(canvas, index_tip_px, ERASER_SIZE, (0, 0, 0), -1)
                prev_point = None

            elif mode == "clear":
                if not clear_triggered:
                    canvas[:] = 0
                    clear_triggered = True
                prev_point = None

            else:
                prev_point = None              # idle — lift pen

            # Reset clear debounce when fingers come down
            if mode != "clear":
                clear_triggered = False

            # Draw fingertip cursor dot on the video layer (not canvas)
            cursor_color = COLORS[active_color_idx][1] if mode == "draw" else (80, 80, 80)
            cv2.circle(frame, index_tip_px, BRUSH_SIZE, cursor_color, -1)
            cv2.circle(frame, index_tip_px, BRUSH_SIZE + 1, (255, 255, 255), 1)

            if mode == "erase":
                cv2.circle(frame, index_tip_px, ERASER_SIZE, (80, 80, 80), 2)

        else:
            # No hand detected — lift the pen
            prev_point = None
            mode = "idle"

        #blend canvas onto video frame
        # Wherever canvas is non-black, show canvas color; elsewhere show video.
        canvas_mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(canvas_mask, 1, 255, cv2.THRESH_BINARY)
        frame_bg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)
        composite = cv2.add(frame_bg, canvas_fg)

        # Draw UI on top of composite
        draw_palette(composite, swatch_rects, active_color_idx)
        draw_mode_indicator(composite, mode,
                            COLORS[active_color_idx][1],
                            COLORS[active_color_idx][0])
        draw_help(composite)

        cv2.imshow("Air Canvas", composite)

        # keyboard shortcuts
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:   # q or ESC
            break
        elif key == ord('c'):
            canvas[:] = 0
            prev_point = None
            print("Canvas cleared.")
        elif key == ord('s'):
            filename = "air_canvas_drawing.png"
            cv2.imwrite(filename, canvas)
            print(f"Canvas saved as '{filename}'")

    # Cleanup
    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == "__main__":
    main()