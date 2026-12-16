import matplotlib
matplotlib.use("Agg")
from stitch import cv2, np, kp1, kp2, img3, img4, matches
for ratio in (0.60, 0.75, 0.90):
    good = [a for a,b in matches if a.distance < ratio*b.distance]
    src = np.float32([kp2[m.queryIdx].pt for m in good])
    dst = np.float32([kp1[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src,dst,cv2.RANSAC,5.0)
    print(ratio,len(good),int(mask.sum()),round(100*mask.mean(),1))
    result = cv2.drawMatches(img4,kp2,img3,kp1,good,None,matchesMask=mask.ravel().tolist(),flags=2,matchColor=(50,235,255))
    cv2.imwrite(f"matches{ratio}.jpg",result)
