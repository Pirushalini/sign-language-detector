"""I / O detection from which supporting fingertip is being touched."""
import numpy as np


def detect_io_contact(hands, aspect):
    """Conservative raw-landmark detector for SLSL I and O."""
    if len(hands) != 2:
        return None

    prepared = []
    for hand in hands:
        xy = np.asarray(hand, dtype=np.float32)[:, :2].copy()
        xy[:, 0] *= aspect
        prepared.append(xy)

    fingers = [
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ]

    def straightness(h):
        values = []
        for m, p, d, t in fingers:
            path = (
                np.linalg.norm(h[m] - h[p])
                + np.linalg.norm(h[p] - h[d])
                + np.linalg.norm(h[d] - h[t])
            )
            values.append(
                np.linalg.norm(h[m] - h[t]) / max(path, 1e-6)
            )
        return np.asarray(values)

    candidates = []

    for pointing, support in (
        (prepared[0], prepared[1]),
        (prepared[1], prepared[0]),
    ):
        pr = straightness(pointing)
        sr = straightness(support)

        # Pointing hand: index straight, other fingers folded.
        if pr[0] < 0.83:
            continue
        if np.count_nonzero(pr[1:] < 0.75) < 2:
            continue

        # Supporting hand: mostly open.
        if np.count_nonzero(sr > 0.80) < 3:
            continue

        palm_width = max(
            float(np.linalg.norm(support[5] - support[17])),
            1e-6,
        )

        # Pointing index tip to the five supporting fingertips.
        distances = np.linalg.norm(
            support[[4, 8, 12, 16, 20]] - pointing[8],
            axis=1,
        ) / palm_width

        nearest = int(np.argmin(distances))
        ordered = np.sort(distances)

        # I = middle finger, O = ring finger.
        if nearest not in (2, 3):
            continue

        # Require close contact and a clear nearest fingertip.
        if distances[nearest] > 0.35:
            continue
        if ordered[1] - ordered[0] < 0.14:
            continue

        label = "I" if nearest == 2 else "O"
        candidates.append((label, float(distances[nearest])))

    if len(candidates) != 1:
        return None

    return candidates[0]
