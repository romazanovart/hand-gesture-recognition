from collections import deque
from math import cos, dist, radians
from time import monotonic_ns

import cv2
import mediapipe as mp


FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
STRAIGHT_LIMIT = cos(radians(145))
BENT_LIMIT = cos(radians(125))
V_GAP_LIMIT = 1.15
DISPLAY_NAMES = {
    "Ладонь": "PALM",
    "Кулак": "FIST",
    "V": "V",
    "Неизвестный жест": "UNKNOWN",
    "Руки нет": "NO HAND",
}


def classify_hand(landmarks):
    """Вернуть жест и отношение расстояний, если проверяли условие для V."""
    points = [(point.x, point.y, point.z) for point in landmarks]
    straight = []

    for base, joint, tip in FINGERS:
        a = dist(points[base], points[joint])
        b = dist(points[joint], points[tip])
        c = dist(points[base], points[tip])
        if a == 0 or b == 0:
            return "Неизвестный жест", None

        # По трём расстояниям считаем косинус угла в суставе пальца.
        angle_cos = (a * a + b * b - c * c) / (2 * a * b)
        if angle_cos <= STRAIGHT_LIMIT:
            straight.append(True)
        elif angle_cos >= BENT_LIMIT:
            straight.append(False)
        else:
            return "Неизвестный жест", None

    if all(straight):
        return "Ладонь", None
    if not any(straight):
        return "Кулак", None
    if straight == [True, True, False, False]:
        tip_gap = dist(points[8], points[12])
        base_gap = dist(points[5], points[9])
        if base_gap > 0:
            gap_ratio = tip_gap / base_gap
            if gap_ratio > V_GAP_LIMIT:
                return "V", gap_ratio
            return "Неизвестный жест", gap_ratio
    return "Неизвестный жест", None


def recognize_gesture(landmarks):
    gesture, _ = classify_hand(landmarks)
    return gesture


def stabilize(gesture, recent, previous):
    if gesture == "Руки нет":
        recent.clear()
        return gesture

    recent.append(gesture)
    if len(recent) == 3 and all(item == gesture for item in recent):
        return gesture
    return previous


def create_detector():
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path="models/hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    return vision.HandLandmarker.create_from_options(options)


def analyze_frame(detector, frame, timestamp_ms, on_points=None):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect_for_video(image, timestamp_ms)
    if result.hand_world_landmarks:
        points = result.hand_landmarks[0]
        world_points = result.hand_world_landmarks[0]
        gesture, gap_ratio = classify_hand(world_points)
        if on_points is not None:
            on_points(timestamp_ms, gesture, points, world_points)
        return gesture, points, gap_ratio
    return "Руки нет", [], None


def read_gesture(detector, frame, timestamp_ms, on_points=None):
    gesture, points, _ = analyze_frame(detector, frame, timestamp_ms, on_points)
    return gesture, points


def draw_gesture(frame, gesture, points, show_ids=False, gap_ratio=None):
    if points:
        height, width = frame.shape[:2]
        pixels = [(int(point.x * width), int(point.y * height)) for point in points]
        for bone in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(frame, pixels[bone.start], pixels[bone.end], (190, 210, 220), 2, cv2.LINE_AA)

        if show_ids and gap_ratio is not None:
            color = (80, 235, 110) if gap_ratio > V_GAP_LIMIT else (50, 165, 255)
            cv2.line(frame, pixels[8], pixels[12], color, 3, cv2.LINE_AA)
            cv2.line(frame, pixels[5], pixels[9], color, 3, cv2.LINE_AA)
            text = f"V ratio {gap_ratio:.3f}  (limit {V_GAP_LIMIT})"
            cv2.putText(frame, text, (12, height - 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.putText(frame, text, (12, height - 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 1, cv2.LINE_AA)

        for index, center in enumerate(pixels):
            is_tip = index in (4, 8, 12, 16, 20)
            color = (0, 255, 0) if is_tip else (255, 195, 65)
            cv2.circle(frame, center, 6 if is_tip else 4, color, -1, cv2.LINE_AA)
            if show_ids:
                pos = (center[0] + 5, center[1] - 4)
                cv2.putText(frame, str(index), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (25, 25, 25), 3, cv2.LINE_AA)
                cv2.putText(frame, str(index), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (255, 255, 255), 1, cv2.LINE_AA)

        palm = (0, 5, 9, 13, 17)
        x = sum(points[index].x for index in palm) / len(palm)
        y = sum(points[index].y for index in palm) / len(palm)
        cv2.circle(frame, (int(x * width), int(y * height)), 8, (0, 165, 255), -1)

    label = DISPLAY_NAMES[gesture]
    if points and gesture == "Руки нет":
        label = "..."

    cv2.putText(frame, label, (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 255, 60), 2)


def main(on_points=None):
    with create_detector() as detector:
        camera = cv2.VideoCapture(0)
        last_gesture = "Руки нет"
        recent = deque(maxlen=3)
        show_ids = False
        start = monotonic_ns()
        while True:
            ok, frame = camera.read()
            if not ok:
                break

            timestamp_ms = (monotonic_ns() - start) // 1_000_000
            gesture, points, gap_ratio = analyze_frame(detector, frame, timestamp_ms, on_points)
            gesture = stabilize(gesture, recent, last_gesture)
            if gesture != last_gesture:
                print(gesture, flush=True)
                last_gesture = gesture

            draw_gesture(frame, gesture, points, show_ids, gap_ratio)
            cv2.imshow("Camera", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("i"), ord("I")):
                show_ids = not show_ids
            if key in (ord("q"), 27):
                break

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
