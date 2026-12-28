import cv2,numpy as np,sys
src,out,S=sys.argv[1],sys.argv[2],float(sys.argv[3])
im=cv2.imread(src); H,W=im.shape[:2]
det=cv2.FaceDetectorYN.create('/root/.cache/huggingface/hub/models--opencv--face_detection_yunet/snapshots/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx',"",(W,H),0.6)
_,f=det.detect(im); f=f[np.argmax(f[:,2]*f[:,3])]
x,y,w,h=f[:4]; re,le,nose,ml,mr=f[4:6],f[6:8],f[8:10],f[10:12],f[12:14]
ed=np.linalg.norm(le-re); mc=(ml+mr)/2; em=(re+le)/2
gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
cx=(nose[0]+mc[0])/2
chin=y+h*0.98
# warp lives only in a small ellipse around the lower face (inside hair, never reaching the wall)
E=np.zeros((H,W),np.float32)
cv2.ellipse(E,(int(cx),int((nose[1]+chin)/2+ed*0.1)),(int(w*0.62),int((chin-nose[1])*0.72)),0,0,360,1,-1)
E=cv2.GaussianBlur(E,(0,0),ed*0.12)
# horizontal: pull jaw corners in, strongest at jaw-angle height, none at cheekbones
t=np.clip((gy-nose[1])/(chin-nose[1]),0,1.2)
vy=np.sin(np.clip(t,0,1)*np.pi)**1.2
dx=S*(gx-cx)*vy*E
# vertical: lift chin a little (shorter chin)
dy=S*0.6*(gy-nose[1])*np.clip(t,0,1)**2*E
warp=cv2.remap(im,(gx+dx).astype(np.float32),(gy+dy).astype(np.float32),cv2.INTER_CUBIC)
m=(E>0.002)[...,None]
res=np.where(m,warp,im)
cv2.imwrite(out,res)
