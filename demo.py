"""A reproducible 10-second sequence with known positions for testing."""
import cv2 as cv
import numpy as np


def scene(i):
    img = np.full((480, 854, 3), (44, 49, 45), np.uint8)
    for x in range(23, 854, 74):
        for y in (29, 451):
            cv.circle(img, (x, y), 23, (39, 68, 47), -1)
            cv.circle(img, (x-4, y-4), 16, (52, 88, 57), -1)
    img[62:418] = (61, 55, 51)
    for y in (65, 414):
        cv.line(img, (0,y), (854,y), (170,169,152), 4)
    for x in range(0, 854, 86):
        cv.line(img, (x,240), (x+42,240), (132,129,119), 4)
    t = i/300 * 2*np.pi
    x, y = round(374-301*np.cos(t)), round(210-94*np.sin(t))
    car = img[y:y+60,x:x+106]
    for a in (16, 74):
        for b in (0, 50):
            cv.rectangle(car,(a,b),(a+16,b+9),(19,18,17),-1)
    cv.rectangle(car,(3,5),(102,54),(25,106,252),-1)
    for a in (21,68):
        cv.rectangle(car,(a,10),(a+14,49),(56,39,26),-1)
    for b in (11,41):
        cv.rectangle(car,(5,b),(10,b+7),(22,36,230),-1)
        cv.rectangle(car,(95,b),(100,b+7),(202,244,255),-1)
    cv.putText(car,'09',(38,36),0,.65,(255,255,255),2,cv.LINE_AA)
    return img, (x,y,106,60)
