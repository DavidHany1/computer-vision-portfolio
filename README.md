# Computer vision projects
**David Hany Wisa** · Computer Science, Egyptian Chinese University

[Interactive portfolio](https://davidhany1.github.io/computer-vision-portfolio/) · [Eight-page PDF](portfolio.pdf) · [Python samples](samples.zip) · [Research proposal](https://davidhany1.github.io/computer-vision-portfolio/#proposal)

## How can four matches give a wrong answer?

![Four ORB correspondences between a harbor and a street](mismatch.jpg)

All four ORB matches fit a single homography, even though the images show different places. Four pairs in general position are enough to fit that model. A 100% inlier rate therefore gives little assurance when there are only four candidates.

I tested the two original harbor views and four real frames from a street camera. For each of the three methods, I compared every unordered pair once per ratio setting. This gives seven same-scene pairs and eight different-scene pairs per method. Counts pool method decisions on the same pairs, so the observations are correlated.

| Lowe ratio | Minimum inliers | Different scenes accepted | Same scene accepted |
|---|---:|---:|---:|
| 0.75 | 4 | 17/24 | 21/21 |
| 0.75 | 10 | 0/24 | 21/21 |
| 0.90 | 4 | 23/24 | 21/21 |
| 0.90 | 10 | 3/24 | 21/21 |

The two thresholds are illustrative. These locations look very different, and the street camera stays fixed. A study of similar entrances on unseen routes would be a stronger test. [Results CSV](scene_results.csv) · [Reproduction code](scene_test.py)

## Reproduce the scene test

Use Python 3.12 with NumPy and OpenCV 4.13. Run these commands from the repository root or extracted samples folder.

```sh
python3 -m pip install numpy opencv-python==4.13.0.92
python3 scene_test.py
```

The four grayscale frames come from [OpenCV vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi). To extract them again, pass the video path as the first argument. Frames are zero-indexed. Each input is 800 pixels wide. Matching uses the same feature pipeline as benchmark.py, with a 3-pixel RANSAC tolerance. A missing or invalid homography counts as zero inliers.

## Project demos

| Project | What to look for |
|---|---|
| [Image stitching](https://davidhany1.github.io/computer-vision-portfolio/panorama.mp4) | How candidate pairs become one panorama |
| [MotionLab](https://davidhany1.github.io/computer-vision-portfolio/motion.mp4) | A pedestrian tracked in recorded footage |
| [SmartDesk](https://davidhany1.github.io/computer-vision-portfolio/smartdesk.mp4) | Timing on a controlled phone photo replay |
| [Air Sketch](https://davidhany1.github.io/computer-vision-portfolio/airsketch.mp4) | Landmark tests on two photos followed by simulated strokes |

<img src="harbor.jpg" alt="Stitched harbor panorama" width="51%"> <img src="pedestrian.jpg" alt="Tracking one pedestrian" width="38%">

## Running the individual projects

Run commands from the extracted directory in a Python 3.12 environment. These are selected modules and experiments. Model weights, full GUIs for MotionLab and SmartDesk, and personal camera data are excluded.

## Panorama
Install numpy, matplotlib and opencv-python. Run python sweep.py to rerun the ratio comparison, or python stitch.py to view intermediate figures interactively. The original coursework used a ratio of 0.75. The sweep is a follow-up experiment. OpenCV sample inputs come from https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching (boat1.jpg and boat2.jpg). Different OpenCV versions may change the inlier set.

## Tracking
Run python test_tracking.py with numpy and opencv-python. The test uses demo.py to generate a 300-frame sequence, then checks target loss. The reference position is the upper left corner of the fixed-size target. The separate pedestrian demonstration uses OpenCV vtest.avi.

## SmartDesk
The detection example requires ultralytics and opencv-python. Place the official YOLO11n weights in models/yolo11n.pt (https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt). Run python demo_video.py to download COCO validation photo 112997 and make the controlled video, then python verify_phone.py. The script prints alert transitions and writes detected.jpg. SmartDesk code uses AGPL-3.0 (LICENSE). The dataset and weights retain their own terms.

## Air Sketch
Install Pillow. Run python air_sketch.py --demo example.png for the offline gesture example. For camera use, install mediapipe, opencv-python and Tkinter, run python air_sketch.py --download-model and then python air_sketch.py. The simulated demo does not test webcam accuracy.

## Matching benchmark

Run python benchmark.py from this directory with OpenCV 4.13 and NumPy. It writes results.csv and 10 preview images in media/. The benchmark uses the detectors native to each method, separate from the Harris and SIFT stitching example. For each of the two OpenCV inputs the reference is paired with its own modified copy. Brightness is multiplied by 0.45, rotation is 30 degrees, blur sigma is 2.5 pixels, scale is 0.65 and perspective offsets are in benchmark.py. Black padding stays in the frame. No ground-truth labels were used for the original panorama.

The benchmark uses L2 for SIFT and Hamming for ORB and AKAZE. It keeps up to 1,000 descriptors by response after extraction. Reported error is the median Euclidean distance from each RANSAC inlier's destination to the known projection of its source. A single CPU thread measures feature extraction for both images, matching and RANSAC. Each case has one warm-up and five measured runs. Timing varies with host load. The summary takes the median across the ten image pairs per method. These results describe this small controlled set only.
