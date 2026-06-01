import numpy as np
import pickle
import mediapipe as mp
import cv2
import pickle
import tensorflow as tf
import json
import time
import pyttsx3
import threading

print("all imports done")

def speak(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()
    engine.stop()

with open('label_classes.json', 'r') as f:
    classes = json.load(f)

print("Classes loaded:", classes)

interpreter = tf.lite.Interpreter(model_path='sign_lang_model.tflite')
print("interpreter created")
interpreter.allocate_tensors()
print("tensors allocated")

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("input/output details fetched")
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
print("mediapipe hands initialized...")
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Class labels
LABELS = [chr(i) for i in range(65, 91)]  # 'A' to 'Z'

# -----------------------------
# Start Webcam
# -----------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)
sentence = ""
current_letter = ""
counter = 0
threshold = 20
frame_counter = 0
added = False

dwell_start = None
dwell_start_backspace = None
dwell_start_space = None
dwell_start_tts = None
dwell_time = 2

def is_in_zone(x, y, zone):
    x1, y1, x2, y2 = zone
    return x1 < x < x2 and y1 < y < y2


while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_counter +=1
    if frame_counter % 2 !=0:
        continue
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)
    
    h, w = frame.shape[:2]
    progress_clear = 0
    elapsed_clear = 0

    progress_back = 0
    elapsed_back = 0

    progress_space = 0
    elapsed_space = 0

    progress_tts = 0
    elapsed_tts = 0

    btn_clear = (w - 120, 20, w - 20, 70)
    btn_backspace = (w - 240, 20, w - 130, 70)
    btn_space = (w - 360, 20, w - 250, 70)
    btn_tts = (w - 480, 270, w-370, 340)

    try:
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Extract landmarks
                landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])

                wrist = landmarks[0]                  # landmark 0 = wrist
                normalized = landmarks - wrist        # subtract wrist coordinates
                X = normalized.flatten().reshape(1, -1)# shape: [1,63]
                X = X.astype(np.float32)

                hand_x = int(landmarks[8][0] * w)
                hand_y = int(landmarks[8][1] * h)

                in_button_zone = (
                    is_in_zone(hand_x, hand_y, btn_clear) or
                    is_in_zone(hand_x, hand_y, btn_backspace) or
                    is_in_zone(hand_x, hand_y, btn_space) or
                    is_in_zone(hand_x, hand_y, btn_tts)
                    )


                # Predict
                interpreter.set_tensor(input_details[0]['index'], X)
                interpreter.invoke()

                pred = interpreter.get_tensor(output_details[0]['index'])
                pred_idx = np.argmax(pred)
                pred_label = classes[pred_idx]
                confidence = np.max(pred)
                conf_percentage = confidence*100
            
                if confidence>0.95 and not in_button_zone:
                    if pred_label == current_letter:
                        counter +=1
                    else:
                        counter = 0
                        current_letter = pred_label
                        added = False
                    if counter >= threshold and not added:
                        sentence += current_letter
                        added = True
                #for clear button
                if is_in_zone(hand_x, hand_y, btn_clear):
                    if dwell_start is None:
                        dwell_start = time.time()
                    elapsed_clear = time.time() - dwell_start
                    progress_clear = min(elapsed_clear / dwell_time, 1.0)

                    if elapsed_clear >= dwell_time:
                        sentence = ""
                        dwell_start = None
                else:
                    dwell_start = None
                    progress_clear = 0

                #for backspace button
                if is_in_zone(hand_x, hand_y, btn_backspace):
                    if dwell_start_backspace is None:
                        dwell_start_backspace = time.time()
                    elapsed_back = time.time() - dwell_start_backspace
                    progress_back = min(elapsed_back/dwell_time, 1.0)

                    if elapsed_back >= dwell_time:
                        sentence = sentence[:-1]  # remove last character
                        dwell_start_backspace = None
                else:
                    dwell_start_backspace = None
                    progress_back = 0

                #for space button
                if is_in_zone(hand_x, hand_y, btn_space):
                    if dwell_start_space is None:
                        dwell_start_space = time.time()
                    elapsed_space = time.time() - dwell_start_space
                    progress_space = min(elapsed_space/dwell_time, 1.0)

                    if elapsed_space >= dwell_time:
                        sentence += " "  
                        dwell_start_space = None
                else:
                    dwell_start_space = None
                    progress_space = 0

                #For TTS BUTTON
                if is_in_zone(hand_x, hand_y, btn_tts):
                    if dwell_start_tts is None:
                        dwell_start_tts = time.time()
                    elapsed_tts = time.time() - dwell_start_tts
                    progress_tts = min(elapsed_tts / dwell_time, 1.0)

                    if elapsed_tts >= dwell_time:
                        if sentence:
                            threading.Thread(target=speak, args=(sentence.strip(),)).start()
                        dwell_start_tts = None
                else:
                    dwell_start_tts = None
                    progress_tts = 0
                # Display prediction
                
                cv2.putText(frame, f'Predicted: {pred_label}', (20, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f'Confidence: {conf_percentage:.2f}%', (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    except Exception as e:
        print(f"Error: {e}")
        continue
# CLEAR BUTTON
    x1, y1, x2, y2 = btn_clear
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

    fill_x = int(x1 + (x2 - x1) * progress_clear)
    cv2.rectangle(frame, (x1, y1), (fill_x, y2), (255, 255, 255), -1)

    cv2.putText(frame, "CLEAR", (x1 + 10, y1 + 30),
    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0) if progress_clear > 0.5 else (255, 255, 255), 2, cv2.LINE_AA)
            
#BACKSPACE BUTTON
    x1, y1, x2, y2 = btn_backspace
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    fill_x = int(x1 + (x2 - x1) * progress_back)
    cv2.rectangle(frame, (x1, y1), (fill_x, y2), (255, 255, 255), -1)
    cv2.putText(frame, "BACK", (x1 + 10, y1 + 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0) if progress_back > 0.5 else (255, 255, 255), 2, cv2.LINE_AA)

#SPACE BUTTON
    x1, y1, x2, y2 = btn_space
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    fill_x = int(x1 + (x2 - x1) * progress_space)
    cv2.rectangle(frame, (x1, y1), (fill_x, y2), (255, 255, 255), -1)
    cv2.putText(frame, "SPACE", (x1 + 10, y1 + 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0) if progress_space > 0.5 else (255, 255, 255), 2, cv2.LINE_AA)

#TTS BUTTON
    x1, y1, x2, y2 = btn_tts
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    fill_x = int(x1 + (x2 - x1) * progress_tts)
    cv2.rectangle(frame, (x1, y1), (fill_x, y2), (255, 255, 255), -1)
    cv2.putText(frame, "SPEAK", (x1 + 10, y1 + 30),
    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0) if progress_tts > 0.5 else (255, 255, 255), 2, cv2.LINE_AA)

    overlay = frame.copy()
    cv2.rectangle(overlay, (20, 490), (600, 380), (255, 255, 255), -1)
   
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    cv2.putText(frame, f'sentence: {sentence}', (23, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    frame = cv2.resize(frame, (960, 740))

    cv2.imshow('Sign language detection', frame)

    key = cv2.waitKey(1)
    if key == 27:
        print("exiting...")
        break

cap.release()
cv2.destroyAllWindows()