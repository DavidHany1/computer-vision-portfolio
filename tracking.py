"""Single-object translation tracking. All coordinates are image pixels."""
import cv2 as cv
import numpy as np


def gray(frame):
    return cv.cvtColor(frame, cv.COLOR_BGR2GRAY)


def hue_data(frame):
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    # Hue is unreliable on dark or nearly gray surfaces.
    mask = cv.inRange(hsv, (0, 65, 48), (179, 255, 255))
    return hsv, mask


class Tracker:
    def __init__(self, frame, rect, mode):
        self.mode = mode
        self.box = tuple(map(int, rect))
        self.xy = np.array(rect[:2], dtype=float)
        self.prev = gray(frame)
        self.points = None
        self.lost = False
        x, y, w, h = self.box
        if x < 0 or y < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
            raise ValueError("ROI must be inside the resized frame")
        if min(w, h) < 12:
            raise ValueError("Select a larger region")
        if mode == 'klt':
            self.corners()
            if self.points is None or len(self.points) < 4:
                raise ValueError("Select a textured object with more corners")
        else:
            hsv, mask = hue_data(frame[y:y+h, x:x+w])
            if cv.countNonZero(mask) < .06*w*h:
                raise ValueError("Mean Shift needs a colorful object")
            hist = cv.calcHist([hsv], [0], mask, [36], [0, 180])
            self.hist = cv.normalize(hist, None, 0, 255, cv.NORM_MINMAX)
            self.minimum = .22 * cv.mean(self.response(frame)[y:y+h, x:x+w])[0]

    def corners(self):
        x, y, w, h = self.box
        mask = np.zeros_like(self.prev)
        mask[y+2:y+h-2, x+2:x+w-2] = 255
        self.points = cv.goodFeaturesToTrack(self.prev, 80, .015, 5, mask=mask)

    def response(self, frame):
        hsv, mask = hue_data(frame)
        prob = cv.calcBackProject([hsv], [0], self.hist, [0, 180], 1)
        return cv.bitwise_and(prob, mask)

    def update(self, frame):
        if self.lost:
            return
        x, y, w, h = self.box
        if self.mode == 'mean':
            prob = self.response(frame)
            _, box = cv.meanShift(prob, self.box, (cv.TERM_CRITERIA_COUNT |
                                                   cv.TERM_CRITERIA_EPS, 15, 1))
            a, b, _, _ = box
            self.lost = cv.mean(prob[b:b+h, a:a+w])[0] < self.minimum
            if not self.lost:
                self.box = box
            return

        current = gray(frame)
        # Forward-backward consistency rejects unreliable matches.
        old = self.points
        new, ok, _ = cv.calcOpticalFlowPyrLK(self.prev, current, old, None)
        back, rev, _ = cv.calcOpticalFlowPyrLK(current, self.prev, new, None)
        valid = (ok & rev).ravel().astype(bool)
        valid &= np.linalg.norm((back-old).reshape(-1, 2), axis=1) < 1.5
        delta = (new-old).reshape(-1, 2)
        if valid.sum() < 4:
            self.lost = True
            return
        motion = np.median(delta[valid], axis=0)
        valid &= np.linalg.norm(delta-motion, axis=1) < 3
        if valid.sum() < 4:
            self.lost = True
            return
        self.xy += np.median(delta[valid], axis=0)
        self.xy = np.clip(self.xy, 0, [current.shape[1]-w, current.shape[0]-h])
        a, b = map(int, np.rint(self.xy))
        self.box = a, b, w, h
        self.prev = current
        self.points = new[valid]
        if len(self.points) < 10:
            self.corners()
            self.lost = self.points is None or len(self.points) < 4
