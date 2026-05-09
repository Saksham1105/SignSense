"""
╔══════════════════════════════════════════════════════════════════╗
║  SignSense – Step 1: Collect Training Data                      ║
║                                                                  ║
║  Saves .npy files to:  training/dataset/raw/                    ║
║                                                                  ║
║  Run:  python collect_data.py                                    ║
║                                                                  ║
║  Controls:                                                       ║
║    SPACE  – start recording for current label                   ║
║    N      – skip to next label                                  ║
║    Q      – quit                                                 ║
╚══════════════════════════════════════════════════════════════════╝
"""
import cv2
import mediapipe as mp
import numpy as np
import os, time

# ── Paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, 'dataset', 'raw')
os.makedirs(DATASET_DIR, exist_ok=True)

print(f'\nSaving data to: {DATASET_DIR}\n')

# ── Config ────────────────────────────────────────────────────────────
LABELS = [
    'A','B','C','D','E','F','G','H','I','K',
    'L','M','N','O','P','Q','R','S','T','U',
    'V','W','X','Y','Z',
    'SPACE','DELETE','NOTHING'
]

SAMPLES_PER_CLASS = 350        # Increased
COUNTDOWN_SEC     = 3
CAPTURE_DELAY     = 0.15       # CRITICAL FIX

# ── MediaPipe ─────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.8,   # Increased
    min_tracking_confidence=0.7
)

# ── Feature Extraction ─────────────────────────────────────────────────
def extract_features(hand_landmarks):
    lm  = hand_landmarks.landmark
    pts = np.array([[l.x, l.y, l.z] for l in lm], dtype=np.float32)

    pts -= pts[0]  # translate wrist to origin
    mx = np.max(np.abs(pts))
    if mx > 0:
        pts /= mx  # normalize scale

    return pts.flatten()  # (63,)

# ── UI ────────────────────────────────────────────────────────────────
def draw_ui(frame, label, state, count, total, countdown=None):
    h, w = frame.shape[:2]

    cv2.rectangle(frame, (0,0), (w,90), (15,18,30), -1)
    cv2.putText(frame, f'Sign: {label}', (15,40),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, (140,120,255), 2)

    col = (80,220,100) if state == 'RECORDING' else (200,200,60)
    cv2.putText(frame, state, (15,70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

    if state == 'RECORDING':
        pct = int((count/total)*(w-40))
        cv2.rectangle(frame,(20,h-28),(20+pct,h-10),(80,220,100),-1)
        cv2.rectangle(frame,(20,h-28),(w-20,h-10),(100,100,100),1)
        cv2.putText(frame,f'{count}/{total}',(w//2-30,h-12),
                    cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1)

    if countdown is not None:
        cv2.putText(frame,str(countdown),(w//2-30,h//2),
                    cv2.FONT_HERSHEY_DUPLEX,4.0,(0,200,255),6)

# ── Main Collection ───────────────────────────────────────────────────
def collect():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Cannot open webcam")
        return

    label_idx = 0
    total_labels = len(LABELS)

    print(f"Total labels: {total_labels}")
    print(f"Samples per label: {SAMPLES_PER_CLASS}")
    print("SPACE=start | N=skip | Q=quit\n")

    state = 'WAITING'
    samples = []
    countdown_start = 0
    last_capture_time = 0

    while cap.isOpened() and label_idx < total_labels:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        res = hands.process(rgb)
        label = LABELS[label_idx]

        # Draw landmarks
        if res.multi_hand_landmarks:
            for hl in res.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        # ── STATES ─────────────────────────
        if state == 'WAITING':
            draw_ui(frame, label, f'PRESS SPACE ({label_idx+1}/{total_labels})', 0, SAMPLES_PER_CLASS)

        elif state == 'COUNTDOWN':
            secs = COUNTDOWN_SEC - int(time.time() - countdown_start)
            if secs <= 0:
                state = 'RECORDING'
                samples = []
                last_capture_time = 0
            else:
                draw_ui(frame, label, 'GET READY...', 0, SAMPLES_PER_CLASS, secs)

        elif state == 'RECORDING':
            draw_ui(frame, label, 'RECORDING', len(samples), SAMPLES_PER_CLASS)

            if res.multi_hand_landmarks:
                if time.time() - last_capture_time > CAPTURE_DELAY:
                    features = extract_features(res.multi_hand_landmarks[0])
                    samples.append(features)
                    last_capture_time = time.time()

            if len(samples) >= SAMPLES_PER_CLASS:
                arr = np.array(samples, dtype=np.float32)
                path = os.path.join(DATASET_DIR, f'{label}.npy')
                np.save(path, arr)

                print(f"SAVED {label} → {len(arr)} samples")

                label_idx += 1
                state = 'WAITING'
                samples = []

        # ── Display ───────────────────────
        cv2.imshow("SignSense Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' ') and state == 'WAITING':
            state = 'COUNTDOWN'
            countdown_start = time.time()
        elif key == ord('n') and state == 'WAITING':
            print(f"SKIPPED {label}")
            label_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    print("\nDONE. Now run train_model.py\n")

# ── Run ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    collect()