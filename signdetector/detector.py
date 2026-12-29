"""The public API. Everything the desktop app does, without a window."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Union

import cv2
import numpy as np

from ._quiet import quiet
from .contact import detect_io_contact
from .logic import HoldToAdd, Smoother
from .matcher import Prediction, TemplateMatcher
from .motion import DYNAMIC_LETTERS, MotionRecognizer
from .utils import ONE_HAND_LETTERS, USER_TEMPLATES, HandTracker, build_features, open_camera

ONE_HAND_MAX_DISTANCE = 1.1
MOTION_GUARD_SECONDS = 1.2      # after H or J, ignore the end pose for this long

PathLike = Union[str, Path]


@dataclass
class FrameResult:
    """What the detector knows after one video frame."""

    letter: Optional[str]           # letter currently shown (smoothed), or None
    confidence: float               # 0 to 1
    new_letter: Optional[str]       # set only on the frame where a letter is accepted
    text: str                       # everything accepted so far
    hands: int                      # number of hands seen
    hold_progress: float = 0.0      # 0 to 1, how close the letter is to being accepted
    is_moving: bool = False         # a moving letter (H or J) is being tracked
    prediction: Optional[Prediction] = None     # raw result for this frame, before smoothing
    frame: Optional[np.ndarray] = field(default=None, repr=False)   # BGR picture, if there is one


class SignDetector:
    """Recognises fingerspelled letters.

    threshold:        minimum confidence for a letter to be accepted in video (0 to 1)
    hold_time:        seconds a letter must be held before it is added to the text
    smoothing:        number of video frames used for majority voting
    max_distance:     how different a sign may be from the stored examples
    auto_space:       add a space when the hands are gone for auto_space_delay seconds
    extra_templates:  more template files (.npz) to use besides the built-in ones
    use_builtin:      set to False to use only extra_templates
    """

    def __init__(self, threshold: float = 0.8, hold_time: float = 1.0, smoothing: int = 7,
                 max_distance: float = 1.5, auto_space: bool = False, auto_space_delay: float = 2.0,
                 extra_templates: Sequence[PathLike] = (), use_builtin: bool = True):
        for name, value, low, high in [("threshold", threshold, 0, 1), ("hold_time", hold_time, 0, 60),
                                       ("smoothing", smoothing, 1, 1000),
                                       ("max_distance", max_distance, 0, float("inf")),
                                       ("auto_space_delay", auto_space_delay, 0, 3600)]:
            if not low <= value <= high:        # also catches NaN
                raise ValueError(f"{name} must be between {low} and {high}, got {value}")
        if smoothing != int(smoothing):
            raise ValueError(f"smoothing must be a whole number, got {smoothing}")
        if isinstance(extra_templates, (str, Path)):
            extra_templates = [extra_templates]
        paths = [Path(p) for p in extra_templates]
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(f"Template file not found: {p}")
        if use_builtin:
            paths.append(USER_TEMPLATES)
        self._matcher = TemplateMatcher.from_files(paths, reject_distance=max_distance)
        if not self._matcher.available:
            raise ValueError("No templates loaded. Pass extra_templates or keep use_builtin=True.")
        self._motion = MotionRecognizer.from_files()
        self._smoother = Smoother(int(smoothing))
        self._hold = HoldToAdd(hold_time=hold_time, threshold=threshold,
                               auto_space=auto_space, auto_space_delay=auto_space_delay)
        self._video_tracker: Optional[HandTracker] = None
        self._image_tracker: Optional[HandTracker] = None
        self._text = ""
        self._guard_until = float("-inf")
        self._last_motion = (None, 0.0)

    # ------------------------------------------------------------- one picture
    @property
    def letters(self) -> List[str]:
        """Letters this detector can return."""
        return sorted(set(self._matcher.classes) | {"I", "O"} | set(DYNAMIC_LETTERS))

    def predict(self, image: Union[PathLike, np.ndarray]) -> Prediction:
        """Recognise the letter in one photo (a file path or a BGR array).

        H and J are movements, so they need video: use stream() or process_frame().
        """
        if isinstance(image, (str, Path)):
            picture = _read_image(image)
        else:
            picture = _check_frame(image)
        if self._image_tracker is None:
            self._image_tracker = HandTracker(static_image=True)
        hands, _ = self._image_tracker.process(picture)
        h, w = picture.shape[:2]
        return self.predict_landmarks(hands, aspect=w / h)

    def predict_landmarks(self, hands: Sequence[np.ndarray], aspect: float = 1.0) -> Prediction:
        """Same as predict(), for MediaPipe landmarks you already have.

        hands:  up to two (21, 3) arrays in MediaPipe's normalised coordinates
        aspect: picture width / height
        """
        hands = _check_hands(hands)
        if not hands:
            return Prediction(None, 0.0, rejection_reason="No hands found")
        pred = self._matcher.predict(build_features(hands, aspect=aspect))
        contact = detect_io_contact(hands, aspect)
        if contact is not None:
            label, distance = contact
            pred = Prediction(label, 0.86, [(label, 0.86)], distance)
        if len(hands) == 1 and pred.label is not None:
            if pred.label not in ONE_HAND_LETTERS:
                return Prediction(None, 0.0, pred.top3, pred.distance,
                                  "Single hand shown for two-handed letter")
            if pred.distance > ONE_HAND_MAX_DISTANCE:
                return Prediction(None, 0.0, pred.top3, pred.distance,
                                  f"Single-hand distance {pred.distance:.2f} > max {ONE_HAND_MAX_DISTANCE:.2f}")
        return pred

    # ------------------------------------------------------------------- video
    @property
    def text(self) -> str:
        """All letters accepted so far."""
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        self._text = value
        self._hold.set_text_state(value)

    def reset(self) -> None:
        """Clear the text and forget earlier frames. Call it between two videos."""
        self._smoother.reset()
        self._hold.reset()
        self._motion.reset()
        self._guard_until = float("-inf")
        self._last_motion = (None, 0.0)
        self.text = ""
        if self._video_tracker is not None:
            self._video_tracker.close()
            self._video_tracker = None

    def process_frame(self, frame: np.ndarray, timestamp: Optional[float] = None,
                      draw: bool = False) -> FrameResult:
        """Give the detector the next video frame (BGR, not mirrored).

        timestamp: time of the frame in seconds. Default: now. Pass the video's own
                   time when reading a file, because holding and movement depend on it.
        draw:      draw the hand landmarks on result.frame (your frame is not changed)
        """
        _check_frame(frame)
        if self._video_tracker is None:
            self._video_tracker = HandTracker()
        hands, raw = self._video_tracker.process(frame)
        h, w = frame.shape[:2]
        result = self.process_landmarks(hands, aspect=w / h, timestamp=timestamp)
        if draw:
            frame = frame.copy()
            self._video_tracker.draw(frame, raw)
        result.frame = frame
        return result

    def process_landmarks(self, hands: Sequence[np.ndarray], aspect: float = 1.0,
                          timestamp: Optional[float] = None) -> FrameResult:
        """Same as process_frame(), for MediaPipe landmarks you already have."""
        hands = _check_hands(hands)
        now = time.monotonic() if timestamp is None else float(timestamp)
        n = len(hands)

        motion = self._motion.process_frame(hands, now)
        moving = self._motion.is_tracking
        pred = self.predict_landmarks(hands, aspect) if hands and not moving else None

        # 1. A moving letter (H or J) just finished
        if motion.is_completed and motion.label in DYNAMIC_LETTERS:
            self._smoother.reset()
            self._hold.reset()
            self._guard_until = now + MOTION_GUARD_SECONDS
            self._last_motion = (motion.label, motion.confidence)
            self.text += motion.label
            return FrameResult(motion.label, motion.confidence, motion.label, self.text, n, 1.0,
                               prediction=pred)

        # 2. A moving letter is in progress
        if moving:
            self._smoother.reset()
            return FrameResult(None, 0.0, None, self.text, n, is_moving=True)

        # 3. Just after a moving letter: keep reporting it, ignore the end pose
        label, conf = self._smoother.update(pred)
        if now < self._guard_until:
            return FrameResult(*self._last_motion, None, self.text, n, prediction=pred)

        # 4. Still letters
        event = self._hold.update(label, conf, now, n > 0)
        new = None
        if event is not None:
            new = event.letter if event.kind == "letter" else " "
            self.text += new
        return FrameResult(label, conf, new, self.text, n, self._hold.progress, prediction=pred)

    def stream(self, camera: int = 0, video: Optional[PathLike] = None,
               draw: bool = False) -> Iterator[FrameResult]:
        """Yield a FrameResult for every frame of a webcam or a video file.

        Stop by leaving the loop (break). The text starts empty.
        """
        self.reset()
        if video is not None:
            if not Path(video).is_file():
                raise FileNotFoundError(f"Video not found: {video}")
            with quiet():
                cap = cv2.VideoCapture(str(video))
        else:
            cap = open_camera(camera)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {video}" if video is not None else
                                   f"Cannot open camera {camera}. Check that it is connected, not used by "
                                   "another app, and that this program may use it (privacy settings).")
            if video is None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            index = failures = 0
            while True:
                if index == 0:
                    with quiet():       # a damaged file makes the video reader print messages
                        ok, frame = cap.read()
                else:
                    ok, frame = cap.read()
                if not ok:
                    if video is not None:
                        if index == 0:
                            raise RuntimeError(f"No pictures could be read from video: {video}")
                        return
                    failures += 1
                    if failures > 30:
                        raise RuntimeError("The camera stopped sending pictures.")
                    time.sleep(0.03)
                    continue
                failures = 0
                yield self.process_frame(frame, index / fps if video is not None else None, draw)
                index += 1
        finally:
            cap.release()

    # ----------------------------------------------------------------- closing
    def close(self) -> None:
        """Free MediaPipe. Optional: 'with SignDetector() as d:' does it for you."""
        for tracker in (self._video_tracker, self._image_tracker):
            if tracker is not None:
                tracker.close()
        self._video_tracker = self._image_tracker = None

    def __repr__(self) -> str:
        return (f"SignDetector(threshold={self._hold.threshold}, hold_time={self._hold.hold_time}, "
                f"max_distance={self._matcher.reject_distance}, templates={len(self._matcher.y)})")

    def __enter__(self) -> "SignDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _read_image(path: PathLike) -> np.ndarray:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)       # unlike cv2.imread: any file name, no messages
    picture = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if picture is None:
        raise ValueError(f"Not a readable image: {path}")
    return picture


def _check_frame(frame) -> np.ndarray:
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
            or frame.dtype != np.uint8 or frame.size == 0):
        raise ValueError("Expected a BGR picture: a uint8 numpy array of shape (height, width, 3)")
    return frame


def _check_hands(hands) -> List[np.ndarray]:
    out = [np.asarray(h, dtype=np.float32) for h in hands]
    if len(out) > 2 or any(h.shape != (21, 3) for h in out):
        raise ValueError("Expected up to two hands, each an array of shape (21, 3)")
    if not all(np.isfinite(h).all() for h in out):
        raise ValueError("Landmarks contain NaN or infinity")
    return out


_default: Optional[SignDetector] = None


def predict(image: Union[PathLike, np.ndarray]) -> Prediction:
    """Shortcut: recognise one photo with the default detector."""
    global _default
    if _default is None:
        _default = SignDetector()
    return _default.predict(image)
