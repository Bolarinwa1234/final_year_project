import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from collections import deque

# ── CONFIG ─────────────────────────────────────────────────────────────
LSTM_MODEL_PATH = "jz_lstm2.h5"
LABELS = ["J", "Z"]
SEQUENCE_LENGTH = 50
THRESHOLD = 0.7
# ───────────────────────────────────────────────────────────────────────

# Load model
print("[INFO] Loading LSTM model...")
model = Sequential([
    LSTM(64, return_sequences=True, activation='tanh', input_shape=(50, 63)),
    Dropout(0.3),
    LSTM(64, return_sequences=False, activation='tanh'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(2, activation='softmax')
])
model.load_weights(LSTM_MODEL_PATH)
print(f"[INFO] Model loaded. Input shape: {model.input_shape}")

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)

# Sequence buffer
sequence = deque(maxlen=SEQUENCE_LENGTH)

# Webcam
cap = cv2.VideoCapture(0)
print("[INFO] Starting webcam. Press Q to quit.")
print(f"[INFO] Collecting {SEQUENCE_LENGTH} frames before first prediction...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        # Extract
        lm = hand.landmark
        
        coords = []
        for point in lm:
            coords.extend([point.x, point.y, point.z])
        sequence.append(np.array(coords))  # (63,)

    # Status bar
    filled = len(sequence)
    bar_color = (0, 200, 0) if filled == SEQUENCE_LENGTH else (0, 165, 255)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (30, 30, 30), -1)
    cv2.putText(frame, f"Buffer: {filled}/{SEQUENCE_LENGTH}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, bar_color, 2)

    # Run prediction once buffer is full
    if filled == SEQUENCE_LENGTH:
        input_seq = np.expand_dims(np.array(sequence), axis=0)  # (1, 50, 63)
        prediction = model.predict(input_seq, verbose=0)[0]
        confidence = np.max(prediction)
        predicted_label = LABELS[np.argmax(prediction)]

        # Print to terminal
        print(f"Predicted: {predicted_label}  |  J: {prediction[0]:.3f}  Z: {prediction[1]:.3f}")

        # Overlay on frame
        if confidence >= THRESHOLD:
            cv2.putText(frame, f"{predicted_label} ({confidence*100:.1f}%)",
                        (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 0), 3)
        else:
            cv2.putText(frame, f"Unsure ({confidence*100:.1f}%)",
                        (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 2)

    cv2.imshow("LSTM Test — Press Q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Done.")