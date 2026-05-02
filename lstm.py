
import cv2
import mediapipe as mp
import numpy as np
import os

# Config
SIGNS = ['J', 'Z']
SEQUENCES = 120
FRAMES = 40
DATA_PATH = 'dataset'

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

def extract_landmarks(hand_landmarks):
    return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()

def normalize_landmarks(frame_landmarks):
    landmarks = frame_landmarks.reshape(21, 3)
    wrist = landmarks[0]
    landmarks = landmarks - wrist
    return landmarks.flatten()

# Create folders
for sign in SIGNS:
    for seq in range(SEQUENCES):
        os.makedirs(os.path.join(DATA_PATH, sign, str(seq)), exist_ok=True)

cap = cv2.VideoCapture(0)

for sign in SIGNS:
    for seq in range(SEQUENCES):
        sequence = []
        collecting = False
        last_landmarks = None

        while True:
            ret, frame = cap.read()
            frame = cv2.flip(frame, 1)
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)

            hand_detected = results.multi_hand_landmarks is not None  # track detection

            if hand_detected:
                raw = extract_landmarks(results.multi_hand_landmarks[0])
                last_landmarks = normalize_landmarks(raw)
                mp_drawing.draw_landmarks(frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

            # Only append if collecting AND a hand has been detected at least once
            if collecting and hand_detected:
                sequence.append(last_landmarks)
            elif collecting and not hand_detected and last_landmarks is not None:
                sequence.append(last_landmarks)  # pad with last known frame
                cv2.putText(frame, "HAND NOT DETECTED - PADDING", (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # UI
            status = f"RECORDING {len(sequence)}/{FRAMES}" if collecting else "SPACE to record"
            color = (0, 255, 0) if collecting else (0, 200, 255)
            cv2.putText(frame, f"Sign: {sign} | Seq: {seq+1}/{SEQUENCES}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame, status, (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            frame = cv2.resize(frame, (960, 740))
            cv2.imshow("Collection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and not collecting:
                collecting = True
            if key == 27:
                cap.release()
                cv2.destroyAllWindows()
                exit()

            # Save once we have enough frames
            if collecting and len(sequence) == FRAMES:
                np.save(os.path.join(DATA_PATH, sign, str(seq), 'landmarks.npy'), np.array(sequence))
                print(f"Saved {sign} seq {seq+1}")
                break

cap.release()
cv2.destroyAllWindows()