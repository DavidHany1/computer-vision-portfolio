from pathlib import Path
from collections import Counter
import cv2 as cv

def counts(boxes):
    return Counter(b[0] for b in boxes)

class Detector:
    def __init__(self,custom=False,size=416):
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(min(torch.get_num_threads(),4))
        self.models=[]
        self.size=size
        for file in ['yolo11n']+(['calculator'] if custom else []):
            path=Path('models',file+'.pt')
            if not path.exists():raise FileNotFoundError('Run python -m scripts.fetch_models or train '+file)
            model=YOLO(str(path))
            targets={'calculator'} if file=='calculator' else {'laptop','book','cell phone','cup'}
            self.models.append((model,[i for i,name in model.names.items() if name in targets]))

    def __call__(self,im):
        boxes=[]
        for model,classes in self.models:
            result=model.predict(im,classes=classes,conf=.35,iou=.45,imgsz=self.size,device='cpu',verbose=False)[0]
            for x,y,u,v,c,k in result.boxes.data.cpu().tolist():
                boxes.append((result.names[int(k)],c,*map(int,(x,y,u,v))))
        return boxes

def draw(frame,boxes):
    im=frame.copy()
    for name,c,x,y,u,v in boxes:
        color=(90,155,255) if name=='cell phone' else (152,255,181)
        cv.rectangle(im,(x,y),(u,v),color,1,cv.LINE_AA)
        for i,dx in [(x,1),(u,-1)]:
            for j,dy in [(y,1),(v,-1)]:
                cv.line(im,(i,j),(i+dx*11,j),color,3)
                cv.line(im,(i,j),(i,j+dy*11),color,3)
        label=name.upper() if c is None else f'{name.upper()}  {c:.0%}'
        w=cv.getTextSize(label,0,.45,1)[0][0]+14
        left=max(0,min(x,im.shape[1]-w))
        top=max(0,y-24)
        cv.rectangle(im,(left,top),(left+w,top+22),color,-1)
        cv.putText(im,label,(left+7,top+15),0,.45,(22,26,18),1,cv.LINE_AA)
    return im
