"""Webcam demo without the desktop app. Press Q to quit.

    python examples/use_library.py              webcam
    python examples/use_library.py photo.jpg    one photo
"""
import sys

import cv2

from signdetector import SignDetector

with SignDetector() as detector:
    if len(sys.argv) > 1:  #photo mode
        result = detector.predict(sys.argv[1])
        print(result.label or f"No letter ({result.rejection_reason})", f"{result.confidence:.0%}")
    else:
        for result in detector.stream(camera=0, draw=True):   #webcam mode
            if result.new_letter:
                print(result.new_letter, "->", result.text)
            picture = cv2.flip(result.frame, 1)
            cv2.putText(picture, f"{result.letter or '-'}   {result.text}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (235, 99, 37), 3)
            cv2.imshow("signdetector", picture)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()
