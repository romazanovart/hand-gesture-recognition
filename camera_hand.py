from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp


MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
FINGERTIPS = (4, 8, 12, 16, 20)
PALM_POINTS = (0, 5, 9, 13, 17)


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Не найден файл модели: {MODEL_PATH}")

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise SystemExit("Не удалось открыть камеру 0")

    try:
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Камера перестала отдавать кадры")
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = monotonic_ns() // 1_000_000
                result = detector.detect_for_video(image, timestamp_ms)

                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]
                    height, width = frame.shape[:2]

                    for index in FINGERTIPS:
                        point = hand[index]
                        x = int(point.x * width)
                        y = int(point.y * height)
                        cv2.circle(frame, (x, y), 6, (0, 255, 0), -1)

                    # Берём среднее по запястью и основаниям пальцев.
                    palm_x = sum(hand[index].x for index in PALM_POINTS) / len(PALM_POINTS)
                    palm_y = sum(hand[index].y for index in PALM_POINTS) / len(PALM_POINTS)
                    center = (int(palm_x * width), int(palm_y * height))
                    cv2.circle(frame, center, 8, (0, 165, 255), -1)

                cv2.imshow("Hand points (Q to quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
