import numpy as np
import mediapipe as mp
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import json
import time
import pyttsx3
import threading
from collections import deque

print("All imports done")

# ── TTS ────────────────────────────────────────────────────────────────
def speak(text):
    engine = pyttsx3.init()
    engine.setProperty('rate', 100)
    engine.setProperty('volume', 1.0)
    engine.say(text)
    engine.runAndWait()
    engine.stop()

# ── LOAD MLP (TFLite) ──────────────────────────────────────────────────
with open('label_classes.json', 'r') as f:
    classes = json.load(f)
print("Classes loaded:", classes)

interpreter = tf.lite.Interpreter(model_path='sign_lang_model.tflite')
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("MLP (TFLite) loaded.")

# ── LOAD LSTM ──────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 50
LSTM_LABELS = ["J", "Z"]

lstm_model = Sequential([
    LSTM(64, return_sequences=True, activation='tanh', input_shape=(50, 63)),
    Dropout(0.3),
    LSTM(64, return_sequences=False, activation='tanh'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(2, activation='softmax')
])
lstm_model.load_weights('jz_lstm2.h5')
print("LSTM loaded.")

# ── MEDIAPIPE ──────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ── WEBCAM ─────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)

# ── STATE ──────────────────────────────────────────────────────────────
sentence = ""
current_letter = ""
counter = 0
threshold = 20
frame_counter = 0
added = False

# LSTM sequence buffer + displacement tracking
sequence = deque(maxlen=SEQUENCE_LENGTH)
wrist_history = deque(maxlen=10)          # last 10 wrist positions
DISPLACEMENT_THRESHOLD = 0.03            # tune if needed

# Dwell timers
dwell_start = None
dwell_start_backspace = None
dwell_start_space = None
dwell_start_tts = None
dwell_time = 2

def is_in_zone(x, y, zone):
    x1, y1, x2, y2 = zone
    return x1 < x < x2 and y1 < y < y2

def get_wrist_displacement():
    """Returns max wrist displacement over the recent history window."""
    if len(wrist_history) < 2:
        return 0.0
    positions = np.array(wrist_history)
    diffs = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    return float(np.max(diffs))

# ── MAIN LOOP ──────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_counter += 1
    if frame_counter % 2 != 0:
        continue

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    h, w = frame.shape[:2]

    # Reset progress values each frame
    progress_clear = progress_back = progress_space = progress_tts = 0

    # Button zones
    btn_clear     = (w - 120, 20, w - 20,  70)
    btn_backspace = (w - 240, 20, w - 130, 70)
    btn_space     = (w - 360, 20, w - 250, 70)
    btn_tts       = (w - 480, 270, w - 370, 340)

    # Mode indicator (updated inside hand block)
    mode_label = "MLP"

    try:
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
                wrist = landmarks[0]

                # Track wrist for displacement
                wrist_history.append(wrist[:2])  # x, y only
                displacement = get_wrist_displacement()
                is_dynamic = displacement > DISPLACEMENT_THRESHOLD

                # Index fingertip for button dwell
                hand_x = int(landmarks[8][0] * w)
                hand_y = int(landmarks[8][1] * h)

                in_button_zone = (
                    is_in_zone(hand_x, hand_y, btn_clear) or
                    is_in_zone(hand_x, hand_y, btn_backspace) or
                    is_in_zone(hand_x, hand_y, btn_space) or
                    is_in_zone(hand_x, hand_y, btn_tts)
                )

                # ── RAW coords for LSTM (no normalisation, matches training) ──
                raw_coords = landmarks.flatten()           # (63,)
                sequence.append(raw_coords)

                # ── NORMALISED coords for MLP ──────────────────────────────
                normalised = (landmarks - wrist).flatten().reshape(1, -1).astype(np.float32)

                # ── CLASSIFY ───────────────────────────────────────────────
                if is_dynamic and len(sequence) == SEQUENCE_LENGTH:
                    # LSTM path — J or Z
                    mode_label = "LSTM"
                    input_seq = np.expand_dims(np.array(sequence), axis=0).astype(np.float32)
                    prediction = lstm_model.predict(input_seq, verbose=0)[0]
                    confidence = float(np.max(prediction))
                    pred_label = LSTM_LABELS[np.argmax(prediction)]
                else:
                    # MLP path — static letters
                    mode_label = "MLP"
                    interpreter.set_tensor(input_details[0]['index'], normalised)
                    interpreter.invoke()
                    pred = interpreter.get_tensor(output_details[0]['index'])
                    confidence = float(np.max(pred))
                    pred_label = classes[np.argmax(pred)]

                conf_percentage = confidence * 100

                # ── LETTER COMMIT LOGIC ────────────────────────────────────
                if confidence > 0.95 and not in_button_zone:
                    if pred_label == current_letter:
                        counter += 1
                    else:
                        counter = 0
                        current_letter = pred_label
                        added = False
                    if counter >= threshold and not added:
                        sentence += current_letter
                        added = True

                # ── DWELL BUTTONS ──────────────────────────────────────────
                # Clear
                if is_in_zone(hand_x, hand_y, btn_clear):
                    if dwell_start is None:
                        dwell_start = time.time()
                    elapsed = time.time() - dwell_start
                    progress_clear = min(elapsed / dwell_time, 1.0)
                    if elapsed >= dwell_time:
                        sentence = ""
                        dwell_start = None
                else:
                    dwell_start = None

                # Backspace
                if is_in_zone(hand_x, hand_y, btn_backspace):
                    if dwell_start_backspace is None:
                        dwell_start_backspace = time.time()
                    elapsed = time.time() - dwell_start_backspace
                    progress_back = min(elapsed / dwell_time, 1.0)
                    if elapsed >= dwell_time:
                        sentence = sentence[:-1]
                        dwell_start_backspace = None
                else:
                    dwell_start_backspace = None

                # Space
                if is_in_zone(hand_x, hand_y, btn_space):
                    if dwell_start_space is None:
                        dwell_start_space = time.time()
                    elapsed = time.time() - dwell_start_space
                    progress_space = min(elapsed / dwell_time, 1.0)
                    if elapsed >= dwell_time:
                        sentence += " "
                        dwell_start_space = None
                else:
                    dwell_start_space = None

                # TTS
                if is_in_zone(hand_x, hand_y, btn_tts):
                    if dwell_start_tts is None:
                        dwell_start_tts = time.time()
                    elapsed = time.time() - dwell_start_tts
                    progress_tts = min(elapsed / dwell_time, 1.0)
                    if elapsed >= dwell_time:
                        if sentence:
                            threading.Thread(target=speak, args=(sentence.strip(),)).start()
                        dwell_start_tts = None
                else:
                    dwell_start_tts = None

                # ── PREDICTION OVERLAY ─────────────────────────────────────
                cv2.putText(frame, f'Predicted: {pred_label}', (20, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f'Confidence: {conf_percentage:.2f}%', (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

        # Mode indicator (top left, below prediction)
        mode_color = (0, 165, 255) if mode_label == "LSTM" else (255, 255, 0)
        cv2.putText(frame, f'Mode: {mode_label}', (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2, cv2.LINE_AA)

    except Exception as e:
        print(f"Error: {e}")
        continue

    # ── DRAW BUTTONS ───────────────────────────────────────────────────
    for (zone, progress, label) in [
        (btn_clear,     progress_clear, "CLEAR"),
        (btn_backspace, progress_back,  "BACK"),
        (btn_space,     progress_space, "SPACE"),
        (btn_tts,       progress_tts,   "SPEAK"),
    ]:
        x1, y1, x2, y2 = zone
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        fill_x = int(x1 + (x2 - x1) * progress)
        cv2.rectangle(frame, (x1, y1), (fill_x, y2), (255, 255, 255), -1)
        text_color = (0, 0, 0) if progress > 0.5 else (255, 255, 255)
        cv2.putText(frame, label, (x1 + 10, y1 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2, cv2.LINE_AA)

    # ── SENTENCE BOX ───────────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (20, 380), (600, 490), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    cv2.putText(frame, f'Sentence: {sentence}', (23, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

    frame = cv2.resize(frame, (960, 740))
    cv2.imshow('Sign Language Detection', frame)

    if cv2.waitKey(1) == 27:
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()