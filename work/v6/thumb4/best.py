import cv2,subprocess,sys
for t in [52.2,367.4,115.4]:
    best=None
    for k in range(-9,10):
        T=round(t+k/30,3)
        subprocess.run(['ffmpeg','-v','error','-y','-ss',str(T),'-i','/home/user/work/v11/base.mp4','-frames:v','1','tmp.png'])
        g=cv2.imread('tmp.png',0)[100:700,700:1300]; s=cv2.Laplacian(g,cv2.CV_64F).var()
        if best is None or s>best[0]: best=(s,T); cv2.imwrite(f'src_{t}.png',cv2.imread('tmp.png'))
    print(t,best)
