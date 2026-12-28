import cv2,numpy as np,sys
src,out=sys.argv[1],sys.argv[2]
im=cv2.imread(src)
M='/root/.cache/huggingface/hub/models--opencv--face_detection_yunet/snapshots/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx'
det=cv2.FaceDetectorYN.create(M,"",(1920,1080),0.6); _,f=det.detect(im); f=f[np.argmax(f[:,2]*f[:,3])]
x,y,w,h=f[:4]
# 1) remove compression noise (mild)
den=cv2.fastNlMeansDenoisingColored(im,None,3,3,7,21)
# 2) skin mask inside face area, feathered
ycc=cv2.cvtColor(den,cv2.COLOR_BGR2YCrCb)
skin=cv2.inRange(ycc,(60,135,85),(255,175,135)).astype(np.float32)/255
ell=np.zeros(im.shape[:2],np.float32)
cv2.ellipse(ell,(int(x+w/2),int(y+h*0.55)),(int(w*0.62),int(h*0.75)),0,0,360,1,-1)
ell=cv2.GaussianBlur(ell,(0,0),w*0.08)
# keep eyes, brows, lips sharp: protect regions around landmarks
prot=np.zeros_like(ell)
re,le,ml,mr=f[4:6],f[6:8],f[10:12],f[12:14]; ed=np.linalg.norm(le-re)
for e in (re,le): cv2.ellipse(prot,(int(e[0]),int(e[1]-ed*0.08)),(int(ed*0.32),int(ed*0.22)),0,0,360,1,-1)
mc=(ml+mr)/2; cv2.ellipse(prot,(int(mc[0]),int(mc[1])),(int(np.linalg.norm(mr-ml)*0.62),int(ed*0.3)),0,0,360,1,-1)
prot=cv2.GaussianBlur(prot,(0,0),ed*0.06)
mask=cv2.GaussianBlur(skin,(0,0),3)*ell*(1-prot)
# 3) skin smoothing (bilateral twice, keep texture 35%)
sm=cv2.bilateralFilter(den,0,15,int(ed*0.09)); sm=sm.astype(np.float32)+(den.astype(np.float32)-cv2.GaussianBlur(den,(0,0),1.2).astype(np.float32))*0.45
a=0.6*mask[...,None]
res=den*(1-a)+sm*a
# 4) gentle face lift: brighter, slightly clearer, natural (no yellow)
lab=cv2.cvtColor(np.clip(res,0,255).astype(np.uint8),cv2.COLOR_BGR2LAB).astype(np.float32)
lift=ell*0.065
lab[...,0]=lab[...,0]+(255-lab[...,0])*lift*0.9
res=cv2.cvtColor(np.clip(lab,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR).astype(np.float32)
# 5) eye clarity
bl=cv2.GaussianBlur(res,(0,0),2); eyes=prot[...,None]*0.9
res=res+(res-bl)*eyes
res=np.clip(res,0,255).astype(np.uint8)
FOLD=float(sys.argv[3]) if len(sys.argv)>3 else 0; EYE=float(sys.argv[4]) if len(sys.argv)>4 else 0
nose=f[8:10]
# soften nasolabial fold shadows: lift only darker-than-surroundings pixels along nose wing -> mouth corner
fm=np.zeros(im.shape[:2],np.float32)
for side,mcn in ((-1,ml),(1,mr)):
    p0=(nose[0]+side*ed*0.33, nose[1]+ed*0.05); p1=(mcn[0]+side*ed*0.14, mcn[1]+ed*0.02)
    cv2.line(fm,(int(p0[0]),int(p0[1])),(int(p1[0]),int(p1[1])),1,int(ed*0.3))
fm=cv2.GaussianBlur(fm,(0,0),ed*0.09)
np_=np.zeros_like(fm); cv2.ellipse(np_,(int(nose[0]),int(nose[1]-ed*0.02)),(int(ed*0.46),int(ed*0.3)),0,0,360,1,-1); np_=cv2.GaussianBlur(np_,(0,0),ed*0.05)
mp_=np.zeros_like(fm); cv2.ellipse(mp_,(int(mc[0]-ed*0.09),int(mc[1]+ed*0.05)),(int(np.linalg.norm(mr-ml)*0.46),int(ed*0.27)),0,0,360,1,-1); mp_=cv2.GaussianBlur(mp_,(0,0),ed*0.04)
lf=np.zeros_like(fm); cv2.ellipse(lf,(int(nose[0]),int(mc[1]-ed*0.05)),(int(ed*0.95),int(ed*0.6)),0,0,360,1,-1); lf=cv2.GaussianBlur(lf,(0,0),ed*0.12)
fm=np.maximum(fm,lf*0.8)*cv2.GaussianBlur(skin,(0,0),3)*(1-np_)*(1-mp_); cv2.imwrite('foldmask.png',(fm*255).astype(np.uint8))
lab=cv2.cvtColor(res,cv2.COLOR_BGR2LAB).astype(np.float32)
Lb=cv2.GaussianBlur(lab[...,0],(0,0),ed*0.25)
lab[...,0]+=FOLD*fm*np.clip(Lb-lab[...,0],0,None)
res=cv2.cvtColor(np.clip(lab,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR)
# enlarge eyes slightly (EYE = 0.02 -> 2% at eye centre, fading to 0 at radius)
if EYE>0:
    H,W=res.shape[:2]; gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
    mx,my=gx.copy(),gy.copy()
    for e in (re,le):
        cx,cy=e[0],e[1]; r=ed*0.42
        dx,dy=gx-cx,gy-cy; d=np.sqrt(dx*dx+dy*dy)/r
        k=np.where(d<1,1-EYE*(1-d*d)**2,1).astype(np.float32)
        mx=np.where(d<1,cx+dx*k,mx); my=np.where(d<1,cy+dy*k,my)
    res=cv2.remap(res,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_CUBIC)
# 6) downscale + light sharpen for crisp thumbnail
sm=cv2.resize(res,(1280,720),interpolation=cv2.INTER_AREA)
bl=cv2.GaussianBlur(sm,(0,0),1.0); sm=cv2.addWeighted(sm,1.35,bl,-0.35,0)
cv2.imwrite(out,sm)
