import csv
from datetime import datetime
from pathlib import Path

from camera_hand import main


if __name__ == "__main__":
    folder = Path("logs")
    folder.mkdir(exist_ok=True)
    path = folder / datetime.now().strftime("hand_%Y-%m-%d_%H-%M-%S_%f.csv")

    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time_ms", "raw_gesture", "point_id", "image_x", "image_y",
                         "hand_x_m", "hand_y_m", "hand_z_m"])
        print(f"Координаты точек: {path}", flush=True)

        def write_points(time_ms, gesture, points, world_points):
            for index, (point, world) in enumerate(zip(points, world_points, strict=True)):
                writer.writerow([time_ms, gesture, index, point.x, point.y,
                                 world.x, world.y, world.z])
            file.flush()

        main(on_points=write_points)
