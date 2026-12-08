import cv2
import mediapipe as mp
import pygame
import math
import sys
import numpy as np

from object_3d import Object3D


# ============================================================
# SETTINGS
# ============================================================

WIDTH = 1200
HEIGHT = 750

CAMERA_INDEX = 0

CONFIRM_FRAMES = 6
RELEASE_FRAMES = 5
CLEAR_FRAMES = 15

MOVE_SPEED = 150.0
ROTATE_SPEED = 0.45
SCALE_SPEED = 0.8

GREEN = (0, 255, 100)
WHITE = (255, 255, 255)
RED = (255, 70, 70)
YELLOW = (255, 220, 0)

BG = (20, 20, 20)

COLORS = [
    GREEN,
    (70, 160, 255),
    (255, 220, 0),
    (190, 80, 255),
    (255, 150, 40)
]


# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.65
)


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

if not camera.isOpened():
    print("Camera could not be opened")
    sys.exit()

print("Camera started successfully!")


# ============================================================
# PYGAME
# ============================================================

pygame.init()

screen = pygame.display.set_mode(
    (WIDTH, HEIGHT)
)

pygame.display.set_caption(
    "Gesture 3D"
)

clock = pygame.time.Clock()


# ============================================================
# UI FONTS
# ============================================================

title_font = pygame.font.SysFont(
    "Arial",
    34,
    bold=True
)

subtitle_font = pygame.font.SysFont(
    "Arial",
    18
)

ui_font = pygame.font.SysFont(
    "Arial",
    21,
    bold=True
)

small_font = pygame.font.SysFont(
    "Arial",
    17
)

tiny_font = pygame.font.SysFont(
    "Arial",
    15
)


# ============================================================
# PROJECT DATA
# ============================================================

objects_3d = []

strokes = []

current_stroke = []

mode = "READY"

selected_object = None
last_selected_object = None

previous_pos = None

previous_scale_y = None

candidate = "NONE"
candidate_frames = 0

draw_lost_frames = 0

clear_frames = 0
clear_done = False

one_shot_done = False

color_index = 0


# ============================================================
# BASIC GEOMETRY
# ============================================================

def distance(a, b):

    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2 +
        (a.z - b.z) ** 2
    )


def finger_up(hand, tip, pip):

    wrist = hand.landmark[0]

    tip_distance = distance(
        hand.landmark[tip],
        wrist
    )

    pip_distance = distance(
        hand.landmark[pip],
        wrist
    )

    return tip_distance > pip_distance * 1.12


def finger_states(hand):

    return (
        finger_up(hand, 8, 6),
        finger_up(hand, 12, 10),
        finger_up(hand, 16, 14),
        finger_up(hand, 20, 18)
    )


# ============================================================
# GESTURE DETECTION
# ============================================================

def thumb_up(hand):

    thumb_tip = hand.landmark[4]
    thumb_ip = hand.landmark[3]
    thumb_mcp = hand.landmark[2]

    index, middle, ring, pinky = finger_states(hand)

    return (
        thumb_tip.y < thumb_ip.y - 0.05
        and thumb_ip.y < thumb_mcp.y
        and not index
        and not middle
        and not ring
        and not pinky
    )


def thumb_down(hand):

    thumb_tip = hand.landmark[4]
    thumb_ip = hand.landmark[3]
    thumb_mcp = hand.landmark[2]

    index, middle, ring, pinky = finger_states(hand)

    return (
        thumb_tip.y > thumb_ip.y + 0.05
        and thumb_ip.y > thumb_mcp.y
        and not index
        and not middle
        and not ring
        and not pinky
    )


def draw_gesture(hand):

    index, middle, ring, pinky = finger_states(hand)

    return (
        index
        and not middle
        and not ring
        and not pinky
        and not thumb_up(hand)
        and not thumb_down(hand)
    )


def fist_gesture(hand):

    index, middle, ring, pinky = finger_states(hand)

    return (
        not index
        and not middle
        and not ring
        and not pinky
        and not thumb_up(hand)
        and not thumb_down(hand)
    )


def rotate_gesture(hand):

    index, middle, ring, pinky = finger_states(hand)

    return (
        index
        and middle
        and ring
        and pinky
        and not thumb_up(hand)
        and not thumb_down(hand)
    )


def scale_gesture(hand):

    index, middle, ring, pinky = finger_states(hand)

    return (
        index
        and middle
        and ring
        and not pinky
        and not thumb_up(hand)
        and not thumb_down(hand)
    )


# ============================================================
# EXCLUSIVE CLASSIFIER
# ============================================================

def classify(hand):

    if thumb_up(hand):
        return "COLOR"

    if thumb_down(hand):
        return "DELETE"

    if draw_gesture(hand):
        return "DRAW"

    if scale_gesture(hand):
        return "SCALE"

    if rotate_gesture(hand):
        return "ROTATE"

    if fist_gesture(hand):
        return "MOVE"

    return "NONE"


# ============================================================
# HAND POSITIONS
# ============================================================

def palm_position(hand):

    palm = hand.landmark[9]

    return (
        palm.x * WIDTH,
        palm.y * HEIGHT
    )


def index_position(hand):

    tip = hand.landmark[8]

    return (
        int(tip.x * WIDTH),
        int(tip.y * HEIGHT)
    )


# ============================================================
# CLEAR GESTURE
# ============================================================

def clear_gesture(hand_list):

    if len(hand_list) != 2:
        return False

    hand1 = hand_list[0]
    hand2 = hand_list[1]

    if not rotate_gesture(hand1):
        return False

    if not rotate_gesture(hand2):
        return False

    x1, y1 = palm_position(hand1)
    x2, y2 = palm_position(hand2)

    separation = math.hypot(
        x1 - x2,
        y1 - y2
    )

    if separation < 160:
        return False

    return True


# ============================================================
# STROKE CLEANING
# ============================================================

def clean_stroke(stroke):

    if len(stroke) < 2:
        return stroke

    result = [stroke[0]]

    for point in stroke[1:]:

        last = result[-1]

        d = math.hypot(
            point[0] - last[0],
            point[1] - last[1]
        )

        if d >= 3:
            result.append(point)

    return result


# ============================================================
# SHAPE RECOGNITION
# ============================================================

def recognize_shape(stroke):

    stroke = clean_stroke(stroke)

    if len(stroke) < 20:
        return "unknown"

    points = np.array(
        stroke,
        dtype=np.float32
    )

    contour = points.reshape(
        (-1, 1, 2)
    )

    x, y, w, h = cv2.boundingRect(
        contour
    )

    if w < 50 or h < 50:
        return "unknown"

    aspect = w / float(h)

    perimeter = cv2.arcLength(
        contour,
        True
    )

    area = cv2.contourArea(
        contour
    )

    if perimeter <= 0 or area <= 0:
        return "unknown"

    circularity = (
        4 * math.pi * area
        / (perimeter * perimeter)
    )

    hull = cv2.convexHull(
        contour
    )

    hull_perimeter = cv2.arcLength(
        hull,
        True
    )

    hull_area = cv2.contourArea(
        hull
    )

    # ---------------- CIRCLE ----------------

    if hull_perimeter > 0:

        hull_circularity = (
            4 * math.pi * hull_area
            / (hull_perimeter * hull_perimeter)
        )

        if (
            0.75 <= aspect <= 1.25
            and circularity >= 0.50
            and hull_circularity >= 0.65
        ):
            return "circle"

    # ---------------- POLYGONS ----------------

    counts = []

    for epsilon_ratio in [
        0.02,
        0.03,
        0.04,
        0.05,
        0.06,
        0.08,
        0.10
    ]:

        approx = cv2.approxPolyDP(
            hull,
            epsilon_ratio * hull_perimeter,
            True
        )

        counts.append(
            len(approx)
        )

    if counts.count(3) >= 2:
        return "triangle"

    if counts.count(4) >= 2:

        if 0.78 <= aspect <= 1.25:
            return "square"

        return "rectangle"

    if counts.count(5) >= 2:
        return "pentagon"

    if counts.count(6) >= 2:
        return "hexagon"

    # ---------------- CIRCLE FALLBACK ----------------

    if (
        0.80 <= aspect <= 1.20
        and circularity >= 0.45
    ):
        return "circle"

    # ---------------- OVAL ----------------

    if circularity >= 0.50:
        return "oval"

    # ---------------- FINAL FALLBACK ----------------

    if 0.78 <= aspect <= 1.25:
        return "square"

    return "rectangle"


# ============================================================
# CREATE 3D OBJECT
# ============================================================

def create_object(stroke):

    global selected_object
    global last_selected_object

    shape = recognize_shape(stroke)

    if shape == "unknown":
        return

    xs = [p[0] for p in stroke]
    ys = [p[1] for p in stroke]

    min_x = min(xs)
    max_x = max(xs)

    min_y = min(ys)
    max_y = max(ys)

    width = max_x - min_x
    height = max_y - min_y

    world_x = (
        ((min_x + max_x) / 2 - WIDTH / 2)
        / 150
    )

    world_y = (
        (HEIGHT / 2 - (min_y + max_y) / 2)
        / 150
    )

    depth = max(
        0.7,
        min(width, height) / 150
    )

    obj = Object3D(
        shape=shape,
        position=(
            world_x,
            world_y,
            0
        ),
        rotation=(
            0,
            0,
            0
        ),
        scale=1.0,
        color=COLORS[color_index]
    )

    obj.width = width / 150
    obj.height = height / 150
    obj.depth = depth

    obj.points = stroke.copy()

    # SQUARE

    if shape == "square":

        size = max(
            width,
            height
        ) / 150

        obj.width = size
        obj.height = size
        obj.depth = size

    # CIRCLE

    elif shape == "circle":

        obj.radius = (
            min(width, height)
            / 2
            / 150
        )

        obj.depth = max(
            0.8,
            obj.radius * 1.5
        )

    # OVAL

    elif shape == "oval":

        obj.radius_x = (
            width / 2 / 150
        )

        obj.radius_y = (
            height / 2 / 150
        )

    objects_3d.append(obj)

    for old_obj in objects_3d:
        old_obj.selected = False

    obj.selected = True

    selected_object = obj
    last_selected_object = obj

    print(
        "3D OBJECT CREATED:",
        shape
    )


# ============================================================
# FINISH DRAWING
# ============================================================

def finish_stroke():

    global current_stroke

    if len(current_stroke) < 10:

        current_stroke = []

        return

    stroke = clean_stroke(
        current_stroke.copy()
    )

    if len(stroke) < 20:

        current_stroke = []

        return

    shape = recognize_shape(stroke)

    if shape != "unknown":

        create_object(stroke)

    else:

        strokes.append(stroke)

    current_stroke = []


# ============================================================
# 3D PROJECTION
# ============================================================

def project_point(x, y, z):

    return (
        int(WIDTH / 2 + x * 150),
        int(HEIGHT / 2 - y * 150)
    )


# ============================================================
# OBJECT SELECTION
# ============================================================

def nearest_object(hx, hy):

    if not objects_3d:
        return None

    best = None

    best_distance = float("inf")

    for obj in objects_3d:

        sx, sy = project_point(
            obj.x,
            obj.y,
            obj.z
        )

        d = math.hypot(
            hx - sx,
            hy - sy
        )

        allowed = max(
            180,
            obj.width * obj.scale * 180
        )

        if (
            d < allowed
            and d < best_distance
        ):

            best_distance = d
            best = obj

    if (
        best is None
        and len(objects_3d) == 1
    ):

        best = objects_3d[0]

    return best


def select_object(hx, hy):

    global selected_object
    global last_selected_object

    for obj in objects_3d:
        obj.selected = False

    selected_object = nearest_object(
        hx,
        hy
    )

    if selected_object is not None:

        selected_object.selected = True

        last_selected_object = selected_object

        print(
            "SELECTED:",
            selected_object.shape
        )


# ============================================================
# MOVE
# ============================================================

def move_object(x, y):

    global previous_pos

    if selected_object is None:
        return

    if previous_pos is None:

        previous_pos = (
            x,
            y
        )

        return

    dx = (
        x - previous_pos[0]
    ) / MOVE_SPEED

    dy = -(
        y - previous_pos[1]
    ) / MOVE_SPEED

    selected_object.move(
        dx,
        dy,
        0
    )

    previous_pos = (
        x,
        y
    )


# ============================================================
# ROTATE
# ============================================================

def rotate_object(x, y):

    global previous_pos

    if selected_object is None:
        return

    if previous_pos is None:

        previous_pos = (
            x,
            y
        )

        return

    dx = x - previous_pos[0]
    dy = y - previous_pos[1]

    selected_object.rotate(
        dy * ROTATE_SPEED,
        dx * ROTATE_SPEED,
        0
    )

    previous_pos = (
        x,
        y
    )


# ============================================================
# SCALE
# ============================================================

def scale_object(y):

    global previous_scale_y

    if selected_object is None:
        return

    if previous_scale_y is None:

        previous_scale_y = y

        return

    delta = (
        previous_scale_y - y
    ) / 150

    selected_object.resize(
        delta * SCALE_SPEED
    )

    selected_object.scale = max(
        0.2,
        min(
            4.0,
            selected_object.scale
        )
    )

    previous_scale_y = y


# ============================================================
# POLYGON PRISM
# ============================================================

def polygon_prism(obj, sides):

    w = obj.width * obj.scale
    h = obj.height * obj.scale
    d = obj.depth * obj.scale

    front = []
    back = []

    for i in range(sides):

        angle = (
            -math.pi / 2
            + 2 * math.pi * i / sides
        )

        front_point = (
            math.cos(angle) * w / 2,
            math.sin(angle) * h / 2,
            -d / 2
        )

        back_point = (
            math.cos(angle) * w / 2,
            math.sin(angle) * h / 2,
            d / 2
        )

        front.append(
            project_point(
                *obj.transform_point(
                    front_point
                )
            )
        )

        back.append(
            project_point(
                *obj.transform_point(
                    back_point
                )
            )
        )

    line_width = (
        4 if obj.selected else 2
    )

    pygame.draw.polygon(
        screen,
        obj.color,
        front,
        line_width
    )

    pygame.draw.polygon(
        screen,
        obj.color,
        back,
        line_width
    )

    for i in range(sides):

        pygame.draw.line(
            screen,
            obj.color,
            front[i],
            back[i],
            line_width
        )


# ============================================================
# CUBOID
# ============================================================

def cuboid(obj):

    w = obj.width * obj.scale
    h = obj.height * obj.scale
    d = obj.depth * obj.scale

    front = [

        (-w / 2, -h / 2, -d / 2),

        (w / 2, -h / 2, -d / 2),

        (w / 2, h / 2, -d / 2),

        (-w / 2, h / 2, -d / 2)
    ]

    back = [

        (-w / 2, -h / 2, d / 2),

        (w / 2, -h / 2, d / 2),

        (w / 2, h / 2, d / 2),

        (-w / 2, h / 2, d / 2)
    ]

    front_points = [
        project_point(
            *obj.transform_point(p)
        )
        for p in front
    ]

    back_points = [
        project_point(
            *obj.transform_point(p)
        )
        for p in back
    ]

    line_width = (
        4 if obj.selected else 2
    )

    pygame.draw.polygon(
        screen,
        obj.color,
        front_points,
        line_width
    )

    pygame.draw.polygon(
        screen,
        obj.color,
        back_points,
        line_width
    )

    for i in range(4):

        pygame.draw.line(
            screen,
            obj.color,
            front_points[i],
            back_points[i],
            line_width
        )


# ============================================================
# CYLINDER
# ============================================================

def cylinder(obj, rx=None, ry=None):

    if rx is None:

        rx = getattr(
            obj,
            "radius",
            obj.width / 2
        )

    if ry is None:
        ry = rx

    rx *= obj.scale
    ry *= obj.scale

    depth = (
        obj.depth
        * obj.scale
    )

    top = []
    bottom = []

    for i in range(40):

        angle = (
            2 * math.pi * i / 40
        )

        top_point = (
            rx * math.cos(angle),
            ry * math.sin(angle),
            depth / 2
        )

        bottom_point = (
            rx * math.cos(angle),
            ry * math.sin(angle),
            -depth / 2
        )

        top.append(
            project_point(
                *obj.transform_point(
                    top_point
                )
            )
        )

        bottom.append(
            project_point(
                *obj.transform_point(
                    bottom_point
                )
            )
        )

    line_width = (
        4 if obj.selected else 2
    )

    pygame.draw.polygon(
        screen,
        obj.color,
        top,
        line_width
    )

    pygame.draw.polygon(
        screen,
        obj.color,
        bottom,
        line_width
    )

    for i in range(0, 40, 5):

        pygame.draw.line(
            screen,
            obj.color,
            top[i],
            bottom[i],
            line_width
        )


# ============================================================
# DRAW OBJECT
# ============================================================

def draw_object(obj):

    if obj.shape == "circle":

        cylinder(obj)

    elif obj.shape == "oval":

        cylinder(
            obj,
            getattr(
                obj,
                "radius_x",
                obj.width / 2
            ),
            getattr(
                obj,
                "radius_y",
                obj.height / 2
            )
        )

    elif obj.shape == "triangle":

        polygon_prism(
            obj,
            3
        )

    elif obj.shape in (
        "square",
        "rectangle"
    ):

        cuboid(obj)

    elif obj.shape == "pentagon":

        polygon_prism(
            obj,
            5
        )

    elif obj.shape == "hexagon":

        polygon_prism(
            obj,
            6
        )


# ============================================================
# RESET CONTROLS
# ============================================================

def reset_controls():

    global previous_pos
    global previous_scale_y

    previous_pos = None
    previous_scale_y = None


# ============================================================
# NEW PROFESSIONAL UI
# ============================================================

def draw_ui():

    # ========================================================
    # HEADER
    # ========================================================

    pygame.draw.rect(
        screen,
        (28, 28, 28),
        (0, 0, WIDTH, 82)
    )

    pygame.draw.line(
        screen,
        (70, 70, 70),
        (0, 81),
        (WIDTH, 81),
        2
    )

    title = title_font.render(
        "GESTURE 3D",
        True,
        WHITE
    )

    screen.blit(
        title,
        (28, 10)
    )

    subtitle = subtitle_font.render(
        "Hand-Controlled 3D Workspace",
        True,
        (170, 170, 170)
    )

    screen.blit(
        subtitle,
        (30, 50)
    )

    # ========================================================
    # MODE PANEL
    # ========================================================

    panel_x = WIDTH - 310
    panel_y = 15
    panel_w = 285
    panel_h = 50

    pygame.draw.rect(
        screen,
        (45, 45, 45),
        (
            panel_x,
            panel_y,
            panel_w,
            panel_h
        ),
        border_radius=10
    )

    mode_text = ui_font.render(
        "MODE: " + mode,
        True,
        WHITE
    )

    screen.blit(
        mode_text,
        (
            panel_x + 18,
            panel_y + 12
        )
    )

    # ========================================================
    # LEFT CONTROL PANEL
    # ========================================================

    left_x = 20
    left_y = 105
    left_w = 275
    left_h = 330

    pygame.draw.rect(
        screen,
        (28, 28, 28),
        (
            left_x,
            left_y,
            left_w,
            left_h
        ),
        border_radius=12
    )

    pygame.draw.rect(
        screen,
        (70, 70, 70),
        (
            left_x,
            left_y,
            left_w,
            left_h
        ),
        2,
        border_radius=12
    )

    controls_title = ui_font.render(
        "GESTURE CONTROLS",
        True,
        WHITE
    )

    screen.blit(
        controls_title,
        (
            left_x + 18,
            left_y + 15
        )
    )

    controls = [

        "INDEX FINGER  - DRAW",

        "FIST          - MOVE",

        "OPEN HAND     - ROTATE",

        "3 FINGERS     - SCALE",

        "THUMB UP      - COLOR",

        "THUMB DOWN    - DELETE",

        "BOTH HANDS    - CLEAR"
    ]

    y = left_y + 58

    for text in controls:

        item = small_font.render(
            text,
            True,
            (200, 200, 200)
        )

        screen.blit(
            item,
            (
                left_x + 18,
                y
            )
        )

        y += 38

    # ========================================================
    # PROJECT STATUS
    # ========================================================

    info_x = 20
    info_y = 455
    info_w = 275
    info_h = 145

    pygame.draw.rect(
        screen,
        (28, 28, 28),
        (
            info_x,
            info_y,
            info_w,
            info_h
        ),
        border_radius=12
    )

    pygame.draw.rect(
        screen,
        (70, 70, 70),
        (
            info_x,
            info_y,
            info_w,
            info_h
        ),
        2,
        border_radius=12
    )

    info_title = ui_font.render(
        "PROJECT STATUS",
        True,
        WHITE
    )

    screen.blit(
        info_title,
        (
            info_x + 18,
            info_y + 15
        )
    )

    object_text = small_font.render(
        "Objects: " + str(len(objects_3d)),
        True,
        (200, 200, 200)
    )

    screen.blit(
        object_text,
        (
            info_x + 18,
            info_y + 53
        )
    )

    if selected_object is not None:

        selected_text = (
            "Selected: "
            + selected_object.shape
        )

    else:

        selected_text = "Selected: None"

    selected = small_font.render(
        selected_text,
        True,
        (200, 200, 200)
    )

    screen.blit(
        selected,
        (
            info_x + 18,
            info_y + 82
        )
    )

    color_text = small_font.render(
        "Color: " + str(color_index + 1),
        True,
        COLORS[color_index]
    )

    screen.blit(
        color_text,
        (
            info_x + 18,
            info_y + 111
        )
    )

    # ========================================================
    # BOTTOM INFORMATION
    # ========================================================

    bottom_text = tiny_font.render(
        "Gesture 3D  |  MediaPipe + OpenCV + Pygame",
        True,
        (110, 110, 110)
    )

    screen.blit(
        bottom_text,
        (
            WIDTH - 365,
            HEIGHT - 28
        )
    )


# ============================================================
# MAIN LOOP
# ============================================================

running = True


while running:

    # ========================================================
    # PYGAME EVENTS
    # ========================================================

    for event in pygame.event.get():

        if event.type == pygame.QUIT:

            running = False

    # ========================================================
    # CAMERA
    # ========================================================

    success, frame = camera.read()

    if not success:

        print(
            "Frame read aagala"
        )

        continue

    frame = cv2.flip(
        frame,
        1
    )

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result = hands.process(
        rgb
    )

    hand_list = (

        list(
            result.multi_hand_landmarks
        )

        if result.multi_hand_landmarks

        else []
    )

    # ========================================================
    # TWO HANDS = CLEAR
    # ========================================================

    if (
        len(hand_list) == 2
        and mode != "DRAW"
        and clear_gesture(hand_list)
    ):

        clear_frames += 1

        mode = "CLEAR"

        cv2.putText(
            frame,
            "BOTH HANDS - CLEAR",
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            YELLOW,
            3
        )

        if (
            clear_frames >= CLEAR_FRAMES
            and not clear_done
        ):

            objects_3d.clear()

            strokes.clear()

            current_stroke.clear()

            selected_object = None

            last_selected_object = None

            mode = "READY"

            candidate = "NONE"

            candidate_frames = 0

            previous_pos = None

            previous_scale_y = None

            clear_done = True

            one_shot_done = True

            print(
                "CLEAR ALL"
            )

    else:

        if len(hand_list) != 2:

            clear_frames = 0
            clear_done = False

        # ====================================================
        # DRAW MODE
        # ====================================================

        if mode == "DRAW":

            if len(hand_list) == 1:

                hand = hand_list[0]

                gesture = classify(hand)

                if gesture == "DRAW":

                    x, y = index_position(
                        hand
                    )

                    current_stroke.append(
                        (x, y)
                    )

                    draw_lost_frames = 0

                    cv2.circle(
                        frame,
                        (x, y),
                        8,
                        GREEN,
                        -1
                    )

                    cv2.putText(
                        frame,
                        "DRAW",
                        (25, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        GREEN,
                        3
                    )

                else:

                    draw_lost_frames += 1

                    cv2.putText(
                        frame,
                        "RELEASE DRAW",
                        (25, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        WHITE,
                        2
                    )

                    if (
                        draw_lost_frames
                        >= RELEASE_FRAMES
                    ):

                        finish_stroke()

                        mode = "READY"

                        candidate = "NONE"

                        candidate_frames = 0

                        draw_lost_frames = 0

                        reset_controls()

            else:

                draw_lost_frames += 1

                if (
                    draw_lost_frames
                    >= RELEASE_FRAMES
                ):

                    finish_stroke()

                    mode = "READY"

                    candidate = "NONE"

                    candidate_frames = 0

                    draw_lost_frames = 0

                    reset_controls()

        # ====================================================
        # NORMAL ONE HAND MODE
        # ====================================================

        elif len(hand_list) == 1:

            hand = hand_list[0]

            gesture = classify(hand)

            hx, hy = palm_position(
                hand
            )

            # =================================================
            # DRAW
            # =================================================

            if gesture == "DRAW":

                if candidate == "DRAW":
                    candidate_frames += 1

                else:
                    candidate = "DRAW"
                    candidate_frames = 1

                if (
                    candidate_frames
                    >= CONFIRM_FRAMES
                ):

                    current_stroke = []

                    mode = "DRAW"

                    candidate = "NONE"

                    candidate_frames = 0

                    draw_lost_frames = 0

                    print(
                        "DRAW STARTED"
                    )

            # =================================================
            # MOVE
            # =================================================

            elif gesture == "MOVE":

                if candidate == "MOVE":
                    candidate_frames += 1

                else:
                    candidate = "MOVE"
                    candidate_frames = 1

                if (
                    candidate_frames
                    >= CONFIRM_FRAMES
                ):

                    if mode != "MOVE":

                        select_object(
                            hx,
                            hy
                        )

                        if selected_object is not None:

                            mode = "MOVE"

                            previous_pos = (
                                hx,
                                hy
                            )

                            print(
                                "MOVE STARTED"
                            )

                    else:

                        move_object(
                            hx,
                            hy
                        )

            # =================================================
            # ROTATE
            # =================================================

            elif gesture == "ROTATE":

                if candidate == "ROTATE":
                    candidate_frames += 1

                else:
                    candidate = "ROTATE"
                    candidate_frames = 1

                if (
                    candidate_frames
                    >= CONFIRM_FRAMES
                ):

                    if mode != "ROTATE":

                        select_object(
                            hx,
                            hy
                        )

                        if selected_object is not None:

                            mode = "ROTATE"

                            previous_pos = (
                                hx,
                                hy
                            )

                            print(
                                "ROTATE STARTED"
                            )

                    else:

                        rotate_object(
                            hx,
                            hy
                        )

            # =================================================
            # SCALE
            # =================================================

            elif gesture == "SCALE":

                if candidate == "SCALE":
                    candidate_frames += 1

                else:
                    candidate = "SCALE"
                    candidate_frames = 1

                if (
                    candidate_frames
                    >= CONFIRM_FRAMES
                ):

                    if mode != "SCALE":

                        select_object(
                            hx,
                            hy
                        )

                        if selected_object is not None:

                            mode = "SCALE"

                            previous_scale_y = hy

                            print(
                                "SCALE STARTED"
                            )

                    else:

                        scale_object(
                            hy
                        )

            # =================================================
            # COLOR
            # =================================================

            elif gesture == "COLOR":

                if candidate == "COLOR":
                    candidate_frames += 1

                else:
                    candidate = "COLOR"
                    candidate_frames = 1

                if (
                    candidate_frames
                    >= CONFIRM_FRAMES
                    and not one_shot_done
                ):

                    target = (
                        selected_object
                        or last_selected_object
                        or nearest_object(
                            hx,
                            hy
                        )
                    )

                    if target is not None:

                        for obj in objects_3d:
                            obj.selected = False

                        target.selected = True

                        selected_object = target

                        last_selected_object = target

                        color_index = (
                            color_index + 1
                        ) % len(COLORS)

                        target.change_color(
                            COLORS[color_index]
                        )

                        print(
                            "COLOR CHANGED"
                        )

                    one_shot_done = True

                    candidate_frames = 0

            # =================================================
            # DELETE
            # =================================================

            elif gesture == "DELETE":

                if candidate == "DELETE":
                    candidate_frames += 1

                else:
                    candidate = "DELETE"
                    candidate_frames = 1

                if (
                    candidate_frames
                    >= CONFIRM_FRAMES
                    and not one_shot_done
                ):

                    target = (
                        selected_object
                        or last_selected_object
                        or nearest_object(
                            hx,
                            hy
                        )
                    )

                    if target is not None:

                        objects_3d.remove(
                            target
                        )

                        if target is selected_object:
                            selected_object = None

                        if target is last_selected_object:
                            last_selected_object = None

                        print(
                            "OBJECT DELETED"
                        )

                    one_shot_done = True

                    candidate_frames = 0

            # =================================================
            # NO VALID GESTURE
            # =================================================

            else:

                candidate = "NONE"

                candidate_frames = 0

                one_shot_done = False

                mode = "READY"

                reset_controls()

        # ====================================================
        # NO HAND
        # ====================================================

        else:

            if mode == "DRAW":

                draw_lost_frames += 1

                if (
                    draw_lost_frames
                    >= RELEASE_FRAMES
                ):

                    finish_stroke()

            mode = "READY"

            candidate = "NONE"

            candidate_frames = 0

            one_shot_done = False

            draw_lost_frames = 0

            reset_controls()

    # ========================================================
    # CAMERA STATUS
    # ========================================================

    if len(hand_list) == 2:

        if clear_gesture(hand_list):

            status = "CLEAR"

        else:

            status = "TWO HANDS"

    elif len(hand_list) == 1:

        gesture = classify(
            hand_list[0]
        )

        status_map = {

            "DRAW":
                "INDEX - DRAW",

            "MOVE":
                "FIST - MOVE",

            "ROTATE":
                "OPEN HAND - ROTATE",

            "SCALE":
                "3 FINGERS - SCALE",

            "COLOR":
                "THUMB UP - COLOR",

            "DELETE":
                "THUMB DOWN - DELETE",

            "NONE":
                "READY"
        }

        status = status_map.get(
            gesture,
            "READY"
        )

    else:

        status = "NO HAND"

    # ========================================================
    # CAMERA TEXT
    # ========================================================

    cv2.putText(
        frame,
        status,
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        WHITE,
        3
    )

    # ========================================================
    # CAMERA WINDOW
    # ========================================================

    cv2.imshow(
        "Gesture Camera",
        frame
    )

    # ========================================================
    # PYGAME WORKSPACE
    # ========================================================

    screen.fill(
        BG
    )

    # ========================================================
    # SAVED FREEHAND STROKES
    # ========================================================

    for stroke in strokes:

        for i in range(
            1,
            len(stroke)
        ):

            pygame.draw.line(
                screen,
                GREEN,
                stroke[i - 1],
                stroke[i],
                3
            )

    # ========================================================
    # CURRENT DRAWING
    # ========================================================

    if len(current_stroke) > 1:

        for i in range(
            1,
            len(current_stroke)
        ):

            pygame.draw.line(
                screen,
                GREEN,
                current_stroke[i - 1],
                current_stroke[i],
                3
            )

    # ========================================================
    # 3D OBJECTS
    # ========================================================

    for obj in objects_3d:

        draw_object(
            obj
        )

    # ========================================================
    # PROFESSIONAL UI
    # ========================================================

    draw_ui()

    # ========================================================
    # DISPLAY
    # ========================================================

    pygame.display.flip()

    clock.tick(60)


# ============================================================
# CLEANUP
# ============================================================

camera.release()

hands.close()

cv2.destroyAllWindows()

pygame.quit()

sys.exit()