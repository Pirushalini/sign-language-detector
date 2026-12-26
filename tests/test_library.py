"""Run with: pytest tests/test_library.py"""
import numpy as np
import pytest

from signdetector import SignDetector
from signdetector.matcher import load_templates
from signdetector.utils import USER_TEMPLATES


def hands_from_template(row):
    """Rebuild landmarks from a stored 132-value template."""
    first = row[:63].reshape(21, 3) * 0.2 + [0.3, 0.6, 0]
    if row[131] < 0.5:
        return [first]
    return [first, row[63:126].reshape(21, 3) * 0.2 + [0.3, 0.6, 0] + row[126:129] * 0.2]


def example(letter):
    X, y, _, _ = load_templates(USER_TEMPLATES)
    n_hands = 1 if letter == "C" else 2
    return next(hands_from_template(x) for x in X[y == letter] if x[130] + x[131] == n_hands)


@pytest.fixture
def detector():
    return SignDetector()


@pytest.mark.parametrize("letter", list("ABCKLZ"))
def test_known_letters(detector, letter):
    assert detector.predict_landmarks(example(letter)).label == letter


def test_no_hands(detector):
    assert detector.predict_landmarks([]).label is None


def test_holding_adds_letter_once(detector):
    results = [detector.process_landmarks(example("A"), timestamp=i / 30) for i in range(90)]
    assert [r.new_letter for r in results if r.new_letter] == ["A"]
    assert detector.text == "A"
    detector.reset()
    assert detector.text == ""


def test_all_letters_listed(detector):
    assert "".join(detector.letters) == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def test_bad_input(detector):
    with pytest.raises(ValueError):
        detector.predict_landmarks([np.zeros((20, 3))])
    with pytest.raises(FileNotFoundError):
        detector.predict("missing.jpg")
    with pytest.raises(FileNotFoundError):
        SignDetector(extra_templates="missing.npz")


def test_third_hand_from_mediapipe_is_ignored(detector):
    """MediaPipe can briefly report three hands; that must not stop the video."""
    from types import SimpleNamespace as NS
    from signdetector.utils import HandTracker

    hands = example("A") + [example("A")[0]]
    found = [NS(landmark=[NS(x=p[0], y=p[1], z=p[2]) for p in h]) for h in hands]
    tracker = HandTracker()
    tracker.close()
    tracker._hands = NS(process=lambda rgb: NS(multi_hand_landmarks=found), close=lambda: None)
    detector._video_tracker = detector._image_tracker = tracker
    frame = np.zeros((100, 100, 3), np.uint8)
    assert detector.process_frame(frame, 0.0).hands == 2
    assert detector.predict(frame).label == "A"
