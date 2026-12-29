"""Fingerspelling recognition (A-Z) from photos, video frames or a webcam.

    from signdetector import SignDetector

    detector = SignDetector()
    print(detector.predict("photo.jpg").label)

    for result in detector.stream(camera=0):
        if result.new_letter:
            print(result.text)
"""
import logging as _logging

from .detector import FrameResult, SignDetector, predict
from .matcher import Prediction

# Library convention: stay silent unless the program using us sets up logging
_logging.getLogger("signdetector").addHandler(_logging.NullHandler())

__version__ = "0.1.0"
__all__ = ["SignDetector", "FrameResult", "Prediction", "predict"]
