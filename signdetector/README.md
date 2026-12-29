# signdetector

Recognises fingerspelled letters (A-Z) from photos, video or a webcam.

## Install

Needs Python 3.9 to 3.12. In the project folder:

```bash
python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -e .
```

From another project, give the path instead: `pip install /path/to/sign-language-detector`

## Use

```python
from signdetector import SignDetector

detector = SignDetector()

# One photo
result = detector.predict("photo.jpg")
print(result.label, result.confidence)      # label is None if nothing matched

# Webcam
for result in detector.stream(camera=0):
    if result.new_letter:
        print(result.new_letter, "->", result.text)

# Video file
for result in detector.stream(video="clip.mp4"):
    ...
```

| Call | Use it for |
| :--- | :--- |
| `predict(image)` | one photo: file path or OpenCV (BGR) array |
| `stream(camera=0)` / `stream(video=...)` | loop over a webcam or a video file |
| `process_frame(frame)` | your own camera loop, one frame at a time |
| `predict_landmarks(hands)` / `process_landmarks(hands)` | MediaPipe landmarks you already have |
| `text`, `reset()` | read or clear the spelled text |

Options: `SignDetector(threshold=0.8, hold_time=1.0, smoothing=7, max_distance=1.5, auto_space=False)`

## Messages and files

- The library prints nothing and writes no log files.
- To see its details while debugging, turn on Python's own logging:
  `logging.basicConfig(level=logging.DEBUG)`
- MediaPipe loads matplotlib, which saves a font list in the user's cache folder on its first run.

## Good to know

- **One detector per video.** Do not share one `SignDetector` between threads.

- **H and J are movements**, so `predict()` on a photo cannot return them. Use video.
- **Do not mirror frames** before passing them in. Mirror only what you display.
- **The Kaggle templates are not included**, because their licence does not allow sharing them.
  On a computer that has the file: `SignDetector(extra_templates="data/templates_external.npz")`.
