# Распознавание жестов кисти

Индивидуальный проект по технологиям программирования. Цель проекта — оценивать положение ключевых точек кисти по видео и распознавать ограниченный набор заранее заданных жестов.

## v1

`camera_hand.py` открывает веб-камеру и отслеживает одну руку через MediaPipe. Пять зелёных точек показывают кончики пальцев. Оранжевая точка — примерный центр ладони. Скрипт считает его по запястью и основаниям четырёх пальцев.

### Запуск

В терминале из папки проекта выполни:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install mediapipe==1.3.0
mkdir -p models
curl -fL 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -o models/hand_landmarker.task
.venv/bin/python camera_hand.py
```

Для выхода нажми **Q** или **Esc** в окне камеры.

### Кадры с камеры

![Ладонь прямо перед камерой](docs/palm-front.png)
![Ладонь под небольшим углом](docs/palm-turned.png)
