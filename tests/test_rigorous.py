"""Strict checks: silence, clean behaviour as a library, bad input, long runs.

Run with: pytest tests
"""
import importlib.metadata
import inspect
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

import signdetector
from signdetector import SignDetector
from signdetector._quiet import quiet
from signdetector.matcher import load_templates
from signdetector.utils import USER_TEMPLATES

BLANK = np.zeros((240, 320, 3), np.uint8)


def hands_from_template(row, size=0.12):
    first = row[:63].reshape(21, 3) * size + [0.4, 0.6, 0]
    if row[131] < 0.5:
        return [first]
    return [first, row[63:126].reshape(21, 3) * size + [0.4, 0.6, 0] + row[126:129] * size]


def examples():
    X, y, _, _ = load_templates(USER_TEMPLATES)
    for row, letter in zip(X, y):
        if row[130] + row[131] == (1 if letter == "C" else 2):
            yield str(letter), hands_from_template(row)


def run(code, cwd, *flags):
    """Run code in a new Python, the way another project would."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, *flags, "-c", code], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=120)


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "blank.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(20):
        out.write(BLANK)
    out.release()
    return path


# ------------------------------------------------------------- no output, no files
USE_EVERYTHING = """
import numpy as np
from signdetector import SignDetector, predict
frame = np.zeros((240, 320, 3), np.uint8)
predict(frame)
with SignDetector() as d:
    d.predict(frame)
    d.process_frame(frame, 0.0, draw=True)
    d.reset()
    d.process_frame(frame, 0.0)
    for bad in ("missing.jpg", __import__("sys").executable):
        try: d.predict(bad)
        except (OSError, ValueError): pass
    try: next(d.stream(camera=99))
    except RuntimeError: pass
"""


def test_prints_nothing_and_writes_no_files(tmp_path):
    result = run(USE_EVERYTHING, tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""
    assert list(tmp_path.iterdir()) == []


def test_real_hands_print_nothing(tmp_path):
    """Set SIGN_PHOTO to a photo with hands: MediaPipe has one more message for that case."""
    photo = os.environ.get("SIGN_PHOTO")
    if not photo:
        pytest.skip("SIGN_PHOTO is not set")
    code = (f"import cv2; from signdetector import SignDetector; f = cv2.imread({photo!r}); d = SignDetector();"
            "d.predict(f); assert [d.process_frame(f, i / 30).hands for i in range(20)][-1] > 0")
    result = run(code, tmp_path)
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")


def test_does_not_touch_the_programs_logging(tmp_path):
    code = ("import logging; root = logging.getLogger(); before = (list(root.handlers), root.level);"
            "from signdetector import SignDetector; import numpy as np;"
            "SignDetector().predict(np.zeros((99, 99, 3), np.uint8));"
            "assert (list(root.handlers), root.level) == before")
    assert run(code, tmp_path).returncode == 0


def test_messages_are_available_when_asked_for(tmp_path):
    code = ("import logging; logging.basicConfig(level=logging.DEBUG, format='%(name)s|%(message)s');"
            "from signdetector import SignDetector; import numpy as np;"
            "SignDetector().predict(np.zeros((99, 99, 3), np.uint8))")
    assert "signdetector|" in run(code, tmp_path).stderr


def test_other_programs_errors_stay_visible(capfd):
    with quiet():
        os.write(2, b"W0000 00:00:1.2 3 noise.cc:1] hidden\n")
        os.write(2, b"E0000 00:00:1.2 3 real.cc:1] problem\n")
        os.write(2, b"my own message\n" * 20000)        # more than a pipe can hold
    os.write(2, b"after\n")
    err = capfd.readouterr().err
    assert "hidden" not in err
    assert "problem" in err and err.count("my own message") == 20000 and err.endswith("after\n")


def test_quiet_leaks_nothing_and_survives_errors(capfd):
    before = len(os.listdir("/dev/fd")) if os.path.isdir("/dev/fd") else 0
    for _ in range(200):
        with pytest.raises(KeyError):
            with quiet():
                raise KeyError
    if before:
        assert len(os.listdir("/dev/fd")) == before
    assert capfd.readouterr().err == ""


def test_no_print_in_the_source():
    for path in Path(signdetector.__file__).parent.glob("*.py"):
        assert not re.search(r"^\s*print\(", re.sub(r'"""[\s\S]*?"""', "", path.read_text(encoding="utf-8")), re.M), path


# ------------------------------------------------------- behaves like a normal library
def test_version_matches_the_installed_package():
    assert importlib.metadata.version("signdetector") == signdetector.__version__


def test_everything_public_exists_and_is_documented():
    for name in signdetector.__all__:
        assert inspect.getdoc(getattr(signdetector, name)), name
    for name, member in inspect.getmembers(SignDetector):
        if not name.startswith("_"):
            assert inspect.getdoc(member), name


def test_type_hints_are_shipped():
    assert (Path(signdetector.__file__).parent / "py.typed").is_file()


def test_repr():
    assert repr(SignDetector(threshold=0.7)).startswith("SignDetector(threshold=0.7")


def test_works_from_another_folder_with_clashing_names(tmp_path):
    for name in ("utils", "matcher", "logic", "motion"):
        (tmp_path / f"{name}.py").write_text("raise RuntimeError('wrong module')")
    assert run("from signdetector import SignDetector; SignDetector()", tmp_path).returncode == 0


def test_no_warnings_from_our_code(tmp_path):
    code = ("import warnings; warnings.filterwarnings('error', module='signdetector');"
            "from signdetector import SignDetector; import numpy as np;"
            "SignDetector().predict(np.zeros((99, 99, 3), np.uint8))")
    result = run(code, tmp_path)
    assert result.returncode == 0, result.stderr


# --------------------------------------------------------------------- recognition
def test_every_stored_example_is_recognised():
    """A sanity check on known examples, not an accuracy measurement."""
    detector = SignDetector()
    results = [(letter, detector.predict_landmarks(hands).label) for letter, hands in examples()]
    assert len(results) > 1000
    assert sum(a == b for a, b in results) / len(results) > 0.97


def test_position_size_and_hand_order_do_not_matter():
    detector = SignDetector()
    seen = {}
    for letter, hands in examples():
        seen.setdefault(letter, hands)
    for letter, hands in seen.items():
        expected = detector.predict_landmarks(hands).label
        assert detector.predict_landmarks([h * 0.6 + [0.2, 0.1, 0] for h in hands]).label == expected
        assert detector.predict_landmarks(hands[::-1]).label == expected


def test_same_input_gives_same_output():
    detector = SignDetector()
    _, hands = next(examples())
    assert detector.predict_landmarks(hands) == detector.predict_landmarks(hands) \
        == SignDetector().predict_landmarks(hands)


def test_input_is_not_changed():
    _, hands = next(examples())
    copies, frame = [h.copy() for h in hands], BLANK.copy()
    with SignDetector() as detector:
        detector.predict_landmarks(hands)
        detector.process_landmarks(hands, timestamp=0)
        detector.process_frame(frame, 0.0, draw=True)
        detector.predict(frame)
    assert all(np.array_equal(a, b) for a, b in zip(hands, copies))
    assert np.array_equal(frame, BLANK)


def test_spelling_a_word():
    seen = {}
    for letter, hands in examples():
        seen.setdefault(letter, hands)
    detector, t, new = SignDetector(), 0.0, ""
    for letter in "BAAZ":
        for hands in [seen[letter]] * 60 + [[]] * 40:
            new += detector.process_landmarks(hands, timestamp=t).new_letter or ""
            t += 1 / 30
    assert detector.text == new == "BAAZ"


def test_detectors_are_independent():
    _, hands = next(examples())
    a, b = SignDetector(), SignDetector()
    for i in range(60):
        a.process_landmarks(hands, timestamp=i / 30)
    assert a.text and b.text == ""


# ------------------------------------------------------------------------ bad input
@pytest.mark.parametrize("bad", [
    None, 5, [1, 2], np.zeros((10, 10), np.uint8), np.zeros((10, 10, 4), np.uint8),
    np.zeros((10, 10, 3), np.float64), np.zeros((0, 10, 3), np.uint8)])
def test_bad_pictures(bad):
    with pytest.raises(ValueError):
        SignDetector().predict(bad)
    with pytest.raises(ValueError):
        SignDetector().process_frame(bad)


@pytest.mark.parametrize("bad", [
    [np.zeros((21, 3))] * 3, [np.zeros((21, 2))], [np.full((21, 3), np.nan)], [np.full((21, 3), np.inf)]])
def test_bad_landmarks(bad):
    with pytest.raises(ValueError):
        SignDetector().predict_landmarks(bad)
    with pytest.raises(ValueError):
        SignDetector().process_landmarks(bad)


@pytest.mark.parametrize("options", [
    {"threshold": 1.5}, {"threshold": -1}, {"threshold": float("nan")}, {"hold_time": -1},
    {"smoothing": 0}, {"smoothing": 2.5}, {"max_distance": -1}, {"use_builtin": False}])
def test_bad_options(options):
    with pytest.raises(ValueError):
        SignDetector(**options)


def test_bad_files(tmp_path, capfd):
    (tmp_path / "text.jpg").write_text("not a picture")
    (tmp_path / "empty.jpg").touch()
    detector = SignDetector()
    for name in ("text.jpg", "empty.jpg"):
        with pytest.raises(ValueError):
            detector.predict(tmp_path / name)
    with pytest.raises(FileNotFoundError):
        detector.predict(tmp_path / "missing.jpg")
    with pytest.raises(FileNotFoundError):
        next(detector.stream(video=tmp_path / "missing.mp4"))
    with pytest.raises(RuntimeError):
        next(detector.stream(video=tmp_path / "text.jpg"))
    assert capfd.readouterr().err == ""


def test_landmarks_with_all_points_equal():
    detector = SignDetector()
    detector.predict_landmarks([np.zeros((21, 3))] * 2)
    for i in range(30):
        detector.process_landmarks([np.zeros((21, 3))] * 2, timestamp=i / 30)


def test_random_landmarks_never_crash():
    rng, detector = np.random.default_rng(0), SignDetector()
    for i in range(3000):
        hands = [rng.normal(0.5, rng.choice([1e-6, 0.1, 50]), (21, 3)) for _ in range(rng.integers(0, 3))]
        result = detector.process_landmarks(hands, float(rng.uniform(0.3, 3)), i / 30)
        assert 0 <= result.confidence <= 1 and 0 <= result.hold_progress <= 1
        assert result.letter is None or result.letter in detector.letters


# ------------------------------------------------------------------- pictures, video
def test_picture_types_and_unusual_file_name(tmp_path):
    path = tmp_path / "படம் 1.png"
    path.write_bytes(cv2.imencode(".png", BLANK)[1].tobytes())
    with SignDetector() as detector:
        assert detector.predict(path) == detector.predict(str(path)) == detector.predict(BLANK)
        for size in ((1, 1), (2000, 30), (1080, 1920)):
            assert detector.predict(np.zeros((*size, 3), np.uint8)).label is None


def test_video_file_and_stopping_early(video):
    with SignDetector() as detector:
        assert len(list(detector.stream(video=video))) == 20
        for _ in detector.stream(video=video):
            break
        assert len(list(detector.stream(video=video))) == 20


def test_usable_again_after_close():
    detector = SignDetector()
    detector.predict(BLANK)
    detector.close()
    detector.close()
    assert detector.predict(BLANK).label is None


def test_many_detectors_and_long_run():
    for _ in range(15):
        with SignDetector() as detector:
            detector.process_frame(BLANK, 0.0)
    _, hands = next(examples())
    detector = SignDetector()
    for i in range(20000):
        detector.process_landmarks(hands if i % 100 < 60 else [], timestamp=i / 30)
    assert len(detector.text) == 200
    assert len(detector._motion._raw_buffer) < 200


def test_one_detector_per_thread():
    errors = []

    def work():
        try:
            with SignDetector() as detector:
                for i in range(10):
                    detector.process_frame(BLANK, i / 30)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert not errors and not any(t.is_alive() for t in threads)
