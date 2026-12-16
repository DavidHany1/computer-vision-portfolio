"""Run from the repository root with Python, OpenCV and NumPy."""
import csv
from time import perf_counter
from pathlib import Path
import numpy as np
import cv2 as cv

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
out=Path("media")
out.mkdir(exist_ok=True)
methods={"SIFT":cv.SIFT_create(nfeatures=1000),"ORB":cv.ORB_create(nfeatures=1000),"AKAZE":cv.AKAZE_create()}
def features(det,img):
    pts,desc=det.detectAndCompute(img,None)
    ix=sorted(range(len(pts)),key=lambda k:-pts[k].response)[:1000]
    return [pts[i] for i in ix],desc[ix]
def trial(det,a,b,H):
    cv.setRNGSeed(42)
    start=perf_counter()
    ka,da=features(det,a)
    kb,db=features(det,b)
    pairs=cv.BFMatcher(det.defaultNorm()).knnMatch(da,db,k=2)
    good=[m for m,n in pairs if m.distance<.75*n.distance]
    p=np.float32([ka[m.queryIdx].pt for m in good])
    q=np.float32([kb[m.trainIdx].pt for m in good])
    fitted,mask=cv.findHomography(p,q,cv.RANSAC,3.0)
    ms=(perf_counter()-start)*1000
    valid=mask.ravel().astype(bool)
    err=np.linalg.norm(cv.perspectiveTransform(p[:,None,:],H)[:,0]-q,axis=1)
    return len(good),int(valid.sum()),100*valid.mean(),np.median(err[valid]),ms

def variants(a):
    h,w=a.shape
    corners=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    transforms={
        "Dim light":(np.eye(3),cv.convertScaleAbs(a,alpha=.45)),
        "Rotation":(np.vstack([cv.getRotationMatrix2D((w/2,h/2),30,1),[0,0,1]]),None),
        "Blur":(np.eye(3),cv.GaussianBlur(a,(0,0),2.5)),
        "Perspective":(cv.getPerspectiveTransform(corners,corners+np.float32([[.17*w,.08*h],[-.06*w,.18*h],[-.01*w,-.03*h],[.04*w,-.16*h]])),None),
        "Scale":(np.vstack([cv.getRotationMatrix2D((w/2,h/2),0,.65),[0,0,1]]),None)}
    for name,(H,b) in transforms.items():
        yield name,H,cv.warpPerspective(a,H,(w,h)) if b is None else b

if __name__=="__main__":
    print(cv.__version__)
    with open("results.csv","w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["image","condition","method","matches","inliers","inlier_pct","median_error_px","median_ms"])
        for num in (1,2):
            a=cv.imread(f"boat{num}.jpg",0)
            a=cv.resize(a,(800,round(800*a.shape[0]/a.shape[1])),interpolation=cv.INTER_AREA)
            for i,(name,H,b) in enumerate(variants(a)):
                cv.imwrite(str(out/f"scene{num}-{i}.jpg"),b)
                for label,det in methods.items():
                    trial(det,a,b,H)
                    runs=[trial(det,a,b,H) for _ in range(5)]
                    n,k,p,e,_=runs[0]
                    assert all(r[:4]==runs[0][:4] for r in runs)
                    writer.writerow([num,name,label,n,k,round(p,2),round(float(e),4),round(float(np.median([r[-1] for r in runs])),2)])
