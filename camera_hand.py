from collections import deque
from math import cos, dist, radians
from time import monotonic_ns

import cv2
import mediapipe as mp


FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
STRAIGHT_LIMIT = cos(radians(145))
BENT_LIMIT = cos(radians(125))
DISPLAY_NAMES = {
    "Ладонь": "PALM",
    "Кулак": "FIST",
    "V": "V",
    "Неизвестный жест": "UNKNOWN",
    "Руки нет": "NO HAND",
}


def recognize_gesture(landmarks):
    points = [(point.x, point.y, point.z) for point in landmarks]
    straight = []

    for base, joint, tip in FINGERS:
        a = dist(points[base], points[joint])
        b = dist(points[joint], points[tip])
        c = dist(points[base], points[tip])
        if a == 0 or b == 0:
            return "Неизвестный жест"

        # По трём расстояниям считаем косинус угла в суставе пальца.
        angle_cos = (a * a + b * b - c * c) / (2 * a * b)
        if angle_cos <= STRAIGHT_LIMIT:
            straight.append(True)
        elif angle_cos >= BENT_LIMIT:
            straight.append(False)
        else:
            return "Неизвестный жест"

    if all(straight):
        return "Ладонь"
    if not any(straight):
        return "Кулак"
    if straight == [True, True, False, False]:
        tip_gap = dist(points[8], points[12])
        base_gap = dist(points[5], points[9])
        if tip_gap > 1.15 * base_gap:
            return "V"
    return "Неизвестный жест"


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


def read_gesture(detector, frame, timestamp_ms):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect_for_video(image, timestamp_ms)
    if result.hand_world_landmarks:
        return recognize_gesture(result.hand_world_landmarks[0]), result.hand_landmarks[0]
    return "Руки нет", []


def draw_gesture(frame, gesture, points):
    if points:
        height, width = frame.shape[:2]
        for index in (4, 8, 12, 16, 20):
            center = (int(points[index].x * width), int(points[index].y * height))
            cv2.circle(frame, center, 6, (0, 255, 0), -1)

        palm = (0, 5, 9, 13, 17)
        x = sum(points[index].x for index in palm) / len(palm)
        y = sum(points[index].y for index in palm) / len(palm)
        cv2.circle(frame, (int(x * width), int(y * height)), 8, (0, 165, 255), -1)

    cv2.putText(frame, DISPLAY_NAMES[gesture], (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 255, 60), 2)


def main():
    with create_detector() as detector:
        camera = cv2.VideoCapture(0)
        last_gesture = "Руки нет"
        recent = deque(maxlen=3)
        while True:
            ok, frame = camera.read()
            if not ok:
                break

            gesture, points = read_gesture(detector, frame, monotonic_ns() // 1_000_000)
            gesture = stabilize(gesture, recent, last_gesture)
            if gesture != last_gesture:
                print(gesture, flush=True)
                last_gesture = gesture

            draw_gesture(frame, gesture, points)
            cv2.imshow("Camera", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
