# Распознавание жестов кисти

Индивидуальный проект по технологиям программирования. Цель проекта — оценивать положение ключевых точек кисти по видео и распознавать ограниченный набор заранее заданных жестов.

## О проекте

`camera_hand.py` открывает веб-камеру и распознаёт ладонь, кулак и V по точкам одной руки. На видео видны кончики пальцев, центр ладони и название жеста. При смене жеста скрипт также выводит результат в терминал.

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

## Кадры из v1

В [v1](https://github.com/romazanovart/hand-gesture-recognition/tree/v1) скрипт рисовал кончики пальцев и примерный центр ладони.

![Ладонь прямо перед камерой](docs/palm-front.png)
![Ладонь под небольшим углом](docs/palm-turned.png)

## Теория и отчёты

[Как определяем точки и жесты](THEORY.md)

- [v2](reports/v2.md) — Распознаём ладонь, кулак и V по углам пальцев.
- [v3](reports/v3.md) — Подтверждаем новый жест по трём кадрам подряд.
- [v4](reports/v4.md) — Проверяем распознавание на размеченных записях.
