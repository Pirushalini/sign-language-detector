"""Fingerspelling recognition (A-Z) from photos, video frames or a webcam.

    from signdetector import SignDetector

    detector = SignDetector()
    print(detector.predict("photo.jpg").label)

    for result in detector.stream(camera=0):
        if result.new_letter:
            print(result.text)
"""
from .detector import FrameResult, SignDetector, predict
from .matcher import Prediction

__version__ = "0.1.0"
__all__ = ["SignDetector", "FrameResult", "Prediction", "predict"]
