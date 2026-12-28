import cv2,subprocess,sys
for t in map(float,sys.argv[1:]):
    best=None
    for k in range(-6,7):
        T=round(t+k/30,3)
        subprocess.run(['ffmpeg','-v','error','-y','-ss',str(T),'-i','/home/user/work/v11/base.mp4','-frames:v','1','tmp.png'])
        im=cv2.imread('tmp.png'); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)[50:700,500:1400]; s=cv2.Laplacian(g,cv2.CV_64F).var()
        if best is None or s>best[0]: best=(s,T); cv2.imwrite(f'n_{t}.png',im)
    print(t,best)
