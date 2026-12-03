from collections import Counter, defaultdict, deque
from pathlib import Path
import sys

import cv2

from camera_hand import create_detector, read_gesture, stabilize


LABELS = {
    "palm": "Ладонь",
    "fist": "Кулак",
    "v": "V",
    "other": "Неизвестный жест",
    "no-hand": "Руки нет",
}


def evaluate(folder):
    takes = defaultdict(list)
    for path in sorted(folder.glob("*.jpg")):
        name = path.stem.split("_")
        if len(name) == 3 and name[0] in LABELS:
            takes[(name[0], name[1])].append(path)

    if not takes:
        raise SystemExit("Нет кадров вида palm_01_001.jpg в указанной папке")

    total = 0
    correct = 0
    for (label, take), paths in sorted(takes.items()):
        expected = LABELS[label]
        raw_counts = Counter()
        stable_counts = Counter()
        recent = deque(maxlen=3)
        stable = "Руки нет"

        with create_detector() as detector:
            for index, path in enumerate(paths):
                frame = cv2.imread(str(path))
                if frame is None:
                    raise SystemExit(f"Не читается кадр {path.name}")
                raw, _ = read_gesture(detector, frame, index * 200)
                stable = stabilize(raw, recent, stable)
                raw_counts[raw] += 1
                stable_counts[stable] += 1

        total += len(paths)
        correct += stable_counts[expected]
        print(f"{label} {take} | {expected} | без фильтра {raw_counts[expected]}/{len(paths)}"
              f" | с фильтром {stable_counts[expected]}/{len(paths)}")
        print("  Ответы:", ", ".join(f"{gesture} {count}" for gesture, count in stable_counts.items()))

    print(f"Всего совпадений: {correct}/{total} ({correct / total:.0%})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Запуск: python evaluate.py папка_с_кадрами")
    evaluate(Path(sys.argv[1]))
