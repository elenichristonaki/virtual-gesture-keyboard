# Virtual Gesture Keyboard

A real-time virtual keyboard controlled through hand gestures using computer vision.

This project uses a webcam and MediaPipe hand tracking to allow users to interact with an on-screen QWERTY keyboard without physical contact.

The application tracks hand landmarks and detects thumb-index finger pinches to recognize key selections.

## Demo

[Watch the Virtual Gesture Keyboard Demo](https://github.com/elenichristonaki/virtual-gesture-keyboard/raw/refs/heads/main/demo/DemoVideo.mp4)

## Features

- Real-time hand tracking using MediaPipe.
- Hand landmark detection and visualization.
- Gesture-based key selection using thumb-index finger pinching.
- Dynamic pinch detection based on hand size.
- Smoothed fingertip tracking for more stable cursor movement.
- Interactive on-screen QWERTY keyboard.
- Visual feedback for hovered and selected keys.
- Support for uppercase and lowercase letters.
- Special keys: Shift, Space, Enter, Backspace and Clear.
- Real-time text display.

## Technologies Used

- Python
- OpenCV
- MediaPipe Tasks
- NumPy

## How It Works

The application captures video frames from the webcam and processes them using MediaPipe Hand Landmarker.

The hand tracking system detects 21 landmarks on the hand. The position of the index fingertip is used to control the virtual cursor.

To select a key, the application measures the distance between the thumb tip and the index fingertip. A dynamic threshold, calculated relative to the palm size, is used to detect a pinch gesture.

Exponential smoothing is applied to the index fingertip coordinates to reduce cursor movement instability.

When a pinch gesture is detected while the cursor is positioned over a key, the corresponding character or command is registered.

## Installation

### Requirements

- Python
- A webcam
- Windows

### 1. Clone the repository

```bash
git clone https://github.com/elenichristonaki/virtual-gesture-keyboard.git
cd virtual-gesture-keyboard
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the hand landmark model

The application requires the MediaPipe Hand Landmarker model.

Place the downloaded model file inside the `models` directory with the following name:

```text
models/hand_landmarker.task
```

The model file is not included in this repository.

### 4. Run the application

```bash
py main.py
```

## Controls

| Gesture / Key | Action |
|---|---|
| Move index finger | Move the virtual cursor |
| Pinch thumb and index finger | Select a key |
| Shift | Toggle uppercase and lowercase |
| Space | Insert a space |
| Enter | Insert a new line |
| Backspace | Delete the last character |
| Clear | Clear the displayed text |
| C | Clear the text using the physical keyboard |
| Q | Quit the application |

## Project Structure

```text
virtual-gesture-keyboard/
├── demo/
│   └── DemoVideo.mp4
├── models/
│   └── hand_landmarker.task (download separately)
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Future Improvements

- Support for additional hand gestures.
- Improved gesture recognition accuracy.
- Customizable keyboard layouts.
- Support for additional operating systems.

## Author

Eleni Christonaki

Computer Science Student

[GitHub](https://github.com/elenichristonaki)