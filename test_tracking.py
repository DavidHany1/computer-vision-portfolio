import numpy as np
from demo import scene
from tracking import Tracker

for mode in ('klt','mean'):
    img, truth = scene(0)
    tracker = Tracker(img, truth, mode)
    errors = []
    for i in range(1,300):
        img, truth = scene(i)
        tracker.update(img)
        assert not tracker.lost, (mode,i)
        errors.append(np.linalg.norm(np.subtract(tracker.box[:2], truth[:2])))
    print(f'{mode}: mean {np.mean(errors):.2f} px, max {max(errors):.2f} px')
    assert max(errors) < 6
    tracker.update(np.zeros_like(img))
    assert tracker.lost
