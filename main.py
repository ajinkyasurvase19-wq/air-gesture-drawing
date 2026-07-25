import cv2
import mediapipe as mp
import numpy as np

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Camera
cap = cv2.VideoCapture(0)

# Canvas
canvas = np.zeros((480, 640, 3), dtype=np.uint8)

prev_x, prev_y = 0, 0

# Default drawing color (Green)
draw_color = (0, 255, 0)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    # Draw Color Toolbar
    cv2.rectangle(frame, (0, 0), (80, 60), (0, 0, 255), -1)      # Red
    cv2.rectangle(frame, (80, 0), (160, 60), (0, 255, 0), -1)     # Green
    cv2.rectangle(frame, (160, 0), (240, 60), (255, 0, 0), -1)    # Blue
    cv2.rectangle(frame, (240, 0), (320, 60), (0, 0, 0), -1)      # Black

    cv2.putText(frame, "R", (30,40), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    cv2.putText(frame, "G", (110,40), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    cv2.putText(frame, "B", (190,40), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    cv2.putText(frame, "E", (270,40), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            h, w, _ = frame.shape

            x = int(hand_landmarks.landmark[8].x * w)
            y = int(hand_landmarks.landmark[8].y * h)

            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)

            # Toolbar selection
            if y < 60:
                if x < 80:
                    draw_color = (0, 0, 255)
                elif x < 160:
                    draw_color = (0, 255, 0)
                elif x < 240:
                    draw_color = (255, 0, 0)
                elif x < 320:
                    draw_color = (0, 0, 0)
            else:
                if prev_x == 0 and prev_y == 0:
                    prev_x = x
                    prev_y = y

                cv2.line(canvas, (prev_x, prev_y), (x, y), draw_color, 5)

                prev_x = x
                prev_y = y

    else:
        prev_x = 0
        prev_y = 0
            # Show windows
    cv2.imshow("Hand Detection", frame)
    cv2.imshow("Canvas", canvas)

    # Keyboard Controls
    key = cv2.waitKey(1) & 0xFF

    # Press C to Clear Canvas
    if key == ord('c'):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)

    # Press S to Save Drawing
    elif key == ord('s'):
        cv2.imwrite("AirCanvas_Drawing.png", canvas)
        print("Drawing Saved Successfully!")

    # Press Q to Quit
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

#=====TO RUN THIS PROGRAM WRITE python main.py IN TERMINAL=====