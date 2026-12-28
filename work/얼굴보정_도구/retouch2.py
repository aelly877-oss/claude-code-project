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
mc=(ml+mr)/2; cv2.ellipse(prot,(int(mc[0]),int(mc[1])),(int(np.linalg.norm(mr-ml)*0.62),int(ed*0.2)),0,0,360,1,-1)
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
# 6) downscale + light sharpen for crisp thumbnail
sm=cv2.resize(res,(1280,720),interpolation=cv2.INTER_AREA)
bl=cv2.GaussianBlur(sm,(0,0),1.0); sm=cv2.addWeighted(sm,1.35,bl,-0.35,0)
cv2.imwrite(out,sm)
