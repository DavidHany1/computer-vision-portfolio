"""Make an optional detector fixture locally from a single COCO validation photo."""
from pathlib import Path
import cv2 as cv
import numpy as np
import subprocess

def create():
    url='https://s3.amazonaws.com/images.cocodataset.org/val2017/000000112997.jpg'
    raw=subprocess.check_output(['curl','-fsSL','--max-time','60',url])
    im=cv.imdecode(np.frombuffer(raw,np.uint8),1)
    h,w=im.shape[:2]
    output=Path('outputs/phone-test.mp4')
    output.parent.mkdir(exist_ok=True)
    writer=cv.VideoWriter(str(output),cv.VideoWriter_fourcc(*'mp4v'),10,(w//2*2,h//2*2))
    if not writer.isOpened():raise RuntimeError('No MPEG-4 encoder')
    try:
        blank=np.full_like(im,88)
        for i in range(200):
            writer.write((im if 60<=i<155 else blank)[:h//2*2,:w//2*2])
    finally:writer.release()
    print(output)
if __name__=='__main__':create()
