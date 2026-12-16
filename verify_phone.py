from detect import Detector,draw
from session import Session
import cv2
v=cv2.VideoCapture('outputs/phone-test.mp4')
print(v.get(7),v.get(5));d=Detector();s=Session();s.toggle(0)
for i in range(int(v.get(7))):
 ok,im=v.read()
 if i%5:continue
 t=i/v.get(5);boxes=d(im);prev=s.warning;s.update(t,any(b[0]=='cell phone' for b in boxes))
 if prev!=s.warning:print(t,s.warning)
 if t==10:cv2.imwrite('detected.jpg',draw(im,boxes));print(boxes)
