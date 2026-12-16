"""Real image pairs. Run with python scene_test.py [path/to/vtest.avi]."""
import sys,csv
from itertools import combinations
from pathlib import Path
import cv2 as cv
import numpy as np
from benchmark import methods,features

def resize(im):
    return cv.resize(im,(800,round(im.shape[0]*800/im.shape[1])),interpolation=cv.INTER_AREA)
def load():
    frames=[resize(cv.imread(f'boat{n}.jpg',0)) for n in (1,2)]
    if len(sys.argv)>1:
        video=cv.VideoCapture(sys.argv[1])
        for idx in range(641):
            ok,frame=video.read()
            if not ok: raise ValueError('Expected at least 641 frames in OpenCV vtest.avi')
            if idx in [40,240,440,640]:
                cv.imwrite(f'street{idx}.png',resize(cv.cvtColor(frame,cv.COLOR_BGR2GRAY)))
        video.release()
    for idx in [40,240,440,640]:
        im=cv.imread(f'street{idx}.png',0)
        if im is None:raise FileNotFoundError('Pass vtest.avi or extract the sample PNGs')
        frames.append(im)
    return frames
def run():
    frames=load()
    labels=['harbor1','harbor2','street40','street240','street440','street640']
    with open('scene_results.csv','w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['reference','query','same_scene','method','ratio','matches','inliers','share_pct'])
        for name,det in methods.items():
            data=[features(det,f) for f in frames]
            for i,j in combinations(range(6),2):
                ka,da=data[i];kb,db=data[j]
                pairs=cv.BFMatcher(det.defaultNorm()).knnMatch(da,db,k=2)
                same=(i<2)==(j<2)
                for ratio in (.75,.9):
                    good=[m for m,n in pairs if m.distance<ratio*n.distance]
                    cnt=0
                    if len(good)>=4:
                        p=np.float32([ka[m.queryIdx].pt for m in good])
                        q=np.float32([kb[m.trainIdx].pt for m in good])
                        cv.setRNGSeed(42)
                        H,mask=cv.findHomography(p,q,cv.RANSAC,3.0)
                        if H is not None and np.isfinite(H).all():
                            cnt=int(mask.sum())
                            if not same and cnt>=4:
                                im=cv.drawMatches(frames[i],ka,frames[j],kb,good,None,matchColor=(0,198,255),matchesMask=mask.ravel().tolist(),flags=2)
                                cv.imwrite(f'media/{name}-{i}-{j}-{ratio}.jpg',im)
                    writer.writerow([labels[i],labels[j],int(same),name,ratio,len(good),cnt,round(cnt*100/max(len(good),1),1)])
if __name__=='__main__':run()
