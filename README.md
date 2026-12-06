# Hand Gesture Controller

A lightweight Python desktop utility that translates real-time webcam hand gestures into OS-level media, volume, and browser tab controls using OpenCV, MediaPipe, and PyAutoGUI.

## Controls

| Gesture | Action |
| :--- | :--- |
| **1 Finger (Index)** | Volume Up |
| **2 Fingers (Index + Middle)** | Volume Down |
| **Open Palm + Swipe Right** | Next Browser Tab (`Ctrl + Tab`) |
| **Open Palm + Swipe Left** | Previous Browser Tab (`Ctrl + Shift + Tab`) |
| **Open Palm (Hold ~0.5s)** | Play / Pause |
| **Closed Fist** | Idle / Safe State |

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt