

\# Virtual Gesture Keyboard



A real-time virtual keyboard controlled using hand gestures.



\## Features



\- Real-time hand tracking using MediaPipe.

\- Hand landmark detection.

\- Virtual QWERTY keyboard displayed on the webcam feed.

\- Key selection using thumb-index finger pinching.

\- Text input displayed on screen.

\- Backspace, space and enter functionality.



\## Technologies



\- Python

\- OpenCV

\- MediaPipe

\- NumPy



\## Installation



Clone the repository:



```bash

git clone https://github.com/elenichristonaki/virtual-gesture-keyboard.git

cd virtual-gesture-keyboard

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Download the MediaPipe Hand Landmarker model and place it in:



```text

models/hand\_landmarker.task

```



Run:



```bash

python main.py

```



\## Controls



\- Move your index finger over a key.

\- Pinch your thumb and index finger to select it.

\- Press Q to quit.

\- Press C to clear the text.


## Demo

[▶ Watch the Virtual Gesture Keyboard Demo](https://github.com/elenichristonaki/virtual-gesture-keyboard/raw/refs/heads/main/demo/DemoVideo.mp4)



\## Author



Eleni Christonaki



