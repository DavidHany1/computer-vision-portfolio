# Computer vision portfolio
David Hany Wisa, Egyptian Chinese University

[Open the six-page portfolio](portfolio.pdf) · [Download the Python samples](samples.zip)

| Project | Method | Evidence |
| --- | --- | --- |
| Panorama | Harris corners, SIFT descriptors and RANSAC | 130 of 185 pairs fit one homography at a 0.75 ratio threshold |
| MotionLab | Lucas–Kanade and Mean Shift | 299 synthetic updates per tracker and a blank-frame loss test |
| SmartDesk | YOLO11n and time-based filtering | Alert on at 8.0 s and off at 16.5 s on a controlled clip |
| Air Sketch | Hand landmarks and separate pen thresholds | Two photo tests and simulated strokes |

[Live site](https://davidhany1.github.io/computer-vision-portfolio/)

Open index.html in a browser for the interactive comparison and motion replays. The measurements describe these examples only.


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
