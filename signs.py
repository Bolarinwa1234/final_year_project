import cv2
import mediapipe as mp
import numpy as np
import os


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)

labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
data = {label: [] for label in labels}


save_path = "sign_data.npy"

cap = cv2.VideoCapture(0)

print("Instructions:")
print("- Show your hand gesture in front of the camera.")
print("- Press the key corresponding to the letter to save a sample.")
print("- Press ESC to finish data collection.")


while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture image. Exiting...")
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    # Draw landmarks on the frame
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Hand Capture", frame)

    # Wait for key press
    key = cv2.waitKey(1)
    if key != -1:
        # ESC key to quit
        if key == 27:
            print("Exiting...")
            break

        # Convert key to uppercase character
        key_char = chr(key).upper()
        if key_char in labels and results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            wrist = hand_landmarks.landmark[0]
            features = []
            for lm in hand_landmarks.landmark:
                # Normalize relative to wrist
                features.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
            features = np.array(features)
            data[key_char].append(features)
            print(f"Captured {len(data[key_char])} samples for letter {key_char}")


try:
    old_data = np.load(save_path, allow_pickle=True).item()
    for label in labels:
        old_data[label].extend(data[label])

    np.save(save_path, old_data)

    print(f"Data saved to {save_path}")
except FileNotFoundError:
    np.save(save_path, data)

    print(f"data saved to {save_path}")


cap.release()
cv2.destroyAllWindows()
