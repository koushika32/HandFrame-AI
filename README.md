# HandFrame AI ✋🖼️

Frame the world with your hands. HandFrame AI is a real-time, gesture-controlled camera app. Form a frame with your fingers, and the live video inside it is transformed by an artistic filter, in place and aligned with the real scene. Snap, pinch, or bring your hands together to switch looks, and freeze the frame as a floating still while the world keeps moving around it.

Everything runs on your CPU using your webcam. No GPU required.

---

✨ Features:

- Hand-framed filters: make an "L" with both hands and a live quadrilateral forms between your fingertips. The filter renders inside the frame with no perspective distortion.
- Hourglass frame: twist one hand and the frame becomes a two-lobe hourglass (bowtie).
- Snap to apply: snap your thumb and middle finger (either hand) to apply the previewed filter to the whole screen.
- Pinch-release: pinch with one hand, release, and the filter is "pulled" into reality while the frame collapses in a 200 ms burst animation.
- Heart / "O" cycling: bring your hands together to cycle through filters and preview them before committing.
- Freeze frame: a synchronized two-hand tap freezes the framed region into a floating still photo, while live video continues around it.
- Palm-normalized detection: all gestures scale with your hand size, so they work at any distance or camera resolution.
- Stable and smooth: EMA smoothing, grace frames, hysteresis thresholds and gesture arbitration reduce jitter and accidental triggers.
- Debug HUD: toggle a live overlay showing state, active/pending filters and per-gesture telemetry.
- Tested: unit, integration and smoke tests for gestures, filters and the compositor.

Filter palette:

 `none` - Clean pass-through video 
 `sepia` - Warm vintage photo tones 
 `sketch` - Grayscale pencil sketch 
 `thermal` - False-color infrared (JET colormap) 
 `spiderverse` - CMYK halftone dots, ink outlines, "on twos" hold and ghost echo 
 `invert` - Full negative 

---

 🖐️ Gestures at a glance

 Snap    - Touch thumb + middle finger, then flick apart quickly - Commits the previewed filter to the     whole screen and advances to the next 
 Two-hand L-frame - Both hands in an "L" (thumb + index out, other fingers curled) - Live filtered  quad    appears between your hands 
 Hourglass - Twist one hand while framing - Frame turns into a two-lobe hourglass 
 Heart / "O" cycle - Bring fingertips together, or bring both hands close - Cycles the pending filter inside the frame 
 Pinch-release - Hold one hand as an anchor, pinch with the other, then release - Commits the filter with a collapse animation 
 Freeze - Quick synchronized thumb-index tap with both hands - Freezes the framed area as a floating still; tap again to unfreeze 

 Keyboard controls

 Key  Action 
 `n`  Cycle the active filter (or the pending filter while a frame is open) 
 `a`  Cycle the full-screen active filter 
 `f` / `c`  Unfreeze and clear the frozen still 
 `h`  Toggle the debug HUD 
 `q` / `Esc`  Quit cleanly 
---

 🧰 Tech Stack

 Language - Python 3.12 
 Computer vision - OpenCV 4.10 
 Hand tracking - MediaPipe 0.10.14 (Hand Landmarker) 
 Numerics - NumPy 
 Testing - pytest-style tests in `tests/` 

---

 🚀 Getting Started

 Prerequisites

- Python 3.12 (MediaPipe 0.10.14 supports 3.8-3.12)
- A working webcam
- Windows, macOS or Linux (developed and tested on Windows)

 1. Clone the repository

```bash
git clone https://github.com/<your-username>/HandFrameAI.git
cd HandFrameAI
```

 2. Create and activate a virtual environment

Windows (PowerShell):
```powershell
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Optional, for running the tests:

```bash
pip install pytest
```

 4. Run the app

```bash
python main.py
```

A window opens with your webcam feed. Press `h` to show the HUD and try a gesture.



 5. Run the tests

```bash
python -m pytest tests
```

---

 🛠️ Troubleshooting

- **Camera won't open or the app hangs:** only one program can use the webcam at a time. Close browsers, Zoom, Teams or other running copies of the app. On Windows you can try `cv2.VideoCapture(0, cv2.CAP_DSHOW)`.
- **Wrong camera:** change the camera index in the capture code (`0`, `1`, ...), especially if you use virtual cameras such as OBS.
- **Gestures not firing:** use even lighting, keep both hands fully in frame, and press `h` to watch the telemetry. All thresholds are palm-normalized and can be tuned in `config.py`.
- **Window not visible:** check the taskbar or use Alt+Tab, as the OpenCV window can open behind your editor.
- **Slow FPS:** lower the capture resolution to 640×480, or increase the `hold` and `cell` values of the `spiderverse` filter.

---

 ➕ Adding your own filters

Filters live in `effects/filters.py`. Each filter takes a BGR `uint8` frame of shape `(h, w, 3)` and returns a frame of the same shape.

```python
def f_my_filter(frame):
    return cv2.GaussianBlur(frame, (15, 15), 0)

FILTERS = [
    ("none", f_none),
    ("my_filter", f_my_filter),
    # ...
]
```

The order of `FILTERS` is the cycle order. If you rename `"none"` or the default filters, update `DEFAULT_PENDING_FILTER` and `DEFAULT_ACTIVE_FILTER` in `config.py`, then run `tests/test_filters.py`.

---

 🗂️ Project Structure

```
HandFrameAI/
├── main.py                  # Entry point
├── app.py                   # Main application loop and pinch-quad logic
├── config.py                # Thresholds and defaults
├── effects/
│   ├── filters.py           # Filter palette
│   ├── compositor.py        # In-place polygon compositing and frozen layer
│   └── transitions.py       # Quad collapse transition
├── gestures/
│   ├── snap.py              # Snap detector
│   ├── l_frame.py           # Two-hand L-frame and hourglass
│   ├── cycle.py             # Heart / "O" cycling
│   ├── pull_release.py      # Pinch-release
│   ├── tap.py               # Synchronized double-tap freeze
│   └── state_machine.py     # IDLE / L_FRAME / PINCH_FRAME / DISMISSING / FROZEN
├── vision/
│   ├── hands.py             # MediaPipe wrapper and palm scale
│   └── geometry.py          # Quad validity, ordering, hourglass math
└── tests/                   # Unit, integration and smoke tests
```

---

 🗺️ Development Stages

HandFrame AI was built in six modular stages, all complete:

1. **(a)** Palm-normalized scale and resilient snap detector
2. **(b)** In-place polygon compositor and quad validation
3. **(c)** Pinch-release and dismissal transitions
4. **(d)** Two-hand L-frame and rotational hourglass
5. **(e)** Gesture-driven filter cycling and refinements
6. **(f)** Freeze gesture and floating still layer

---

 🤝 Contributing

Issues and pull requests are welcome. Please run the test suite before submitting changes.


 🙏 Acknowledgements

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) for hand landmark tracking
- [OpenCV](https://opencv.org/) for image processing
