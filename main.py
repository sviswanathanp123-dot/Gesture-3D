import cv2
import mediapipe as mp
import numpy as np

# -----------------------------
# MediaPipe Setup
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# Camera
# -----------------------------
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera open aagala")
    exit()

print("Camera started successfully!")

# -----------------------------
# Canvas
# -----------------------------
canvas = None
previous_point = None


# -----------------------------
# DRAW Gesture
# -----------------------------
def is_index_up(hand):

    index_up = (
        hand.landmark[8].y < hand.landmark[6].y
    )

    middle_down = (
        hand.landmark[12].y > hand.landmark[10].y
    )

    ring_down = (
        hand.landmark[16].y > hand.landmark[14].y
    )

    pinky_down = (
        hand.landmark[20].y > hand.landmark[18].y
    )

    return index_up and middle_down and ring_down and pinky_down


# -----------------------------
# Main Loop
# -----------------------------
while True:

    success, frame = camera.read()

    if not success:
        print("Frame read aagala")
        break

    # Mirror
    frame = cv2.flip(frame, 1)

    # Create canvas
    if canvas is None:
        canvas = np.zeros_like(frame)

    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands
    result = hands.process(rgb)

    # -----------------------------
    # HAND DETECTED
    # -----------------------------
    if result.multi_hand_landmarks:

        hand_count = len(result.multi_hand_landmarks)

        # =========================
        # TWO HANDS = CLEAR
        # =========================
        if hand_count == 2:

            for hand in result.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

            canvas = np.zeros_like(frame)
            previous_point = None

            cv2.putText(
                frame,
                "CLEAR",
                (50, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 255),
                3
            )

        # =========================
        # ONE HAND
        # =========================
        else:

            hand = result.multi_hand_landmarks[0]

            # Draw skeleton
            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            # Index fingertip
            tip = hand.landmark[8]

            height, width, _ = frame.shape

            x = int(tip.x * width)
            y = int(tip.y * height)

            # Green fingertip
            cv2.circle(
                frame,
                (x, y),
                12,
                (0, 255, 0),
                -1
            )

            # =========================
            # DRAW
            # =========================
            if is_index_up(hand):

                cv2.putText(
                    frame,
                    "DRAW",
                    (50, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 0),
                    3
                )

                if previous_point is not None:

                    cv2.line(
                        canvas,
                        previous_point,
                        (x, y),
                        (255, 0, 0),
                        5
                    )

                previous_point = (x, y)

            else:

                cv2.putText(
                    frame,
                    "NO DRAW",
                    (50, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    3
                )

                previous_point = None

    else:

        previous_point = None

    # -----------------------------
    # Combine camera + drawing
    # -----------------------------
    output = cv2.add(
        frame,
        canvas
    )

    # Show
    cv2.imshow(
        "Gesture3D",
        output
    )

    # Only for closing during development
    if cv2.waitKey(1) & 0xFF == 27:
        break


camera.release()
hands.close()
cv2.destroyAllWindows()