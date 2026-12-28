import cv2,numpy as np,sys
src,out,S=sys.argv[1],sys.argv[2],float(sys.argv[3])
im=cv2.imread(src); H,W=im.shape[:2]
det=cv2.FaceDetectorYN.create('/root/.cache/huggingface/hub/models--opencv--face_detection_yunet/snapshots/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx',"",(W,H),0.6)
_,f=det.detect(im); f=f[np.argmax(f[:,2]*f[:,3])]
x,y,w,h=f[:4]; re,le,nose,ml,mr=f[4:6],f[6:8],f[8:10],f[10:12],f[12:14]
ed=np.linalg.norm(le-re); em=(re+le)/2; mc=(ml+mr)/2
gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
# face centre line from eyes to mouth, extended to chin
t=(gy-em[1])/(mc[1]-em[1]); cx=em[0]+(mc[0]-ed*0.06-em[0])*t
R=w*0.5
yt=nose[1]; yc=y+h*1.02
gy_w=np.clip((gy-yt)/(mc[1]-yt),0,1)**1.5*np.clip((yc+ed*0.3-gy)/(ed*0.5),0,1)
d=np.abs(gx-cx)/R
gx_w=np.where(d<1,d,np.clip(1-(d-1)/0.7,0,1))
wgt=gy_w*gx_w
wgt=cv2.GaussianBlur(wgt,(0,0),ed*0.15)
mx=gx+S*(gx-cx)*wgt
cv2.imwrite(out,cv2.remap(im,mx.astype(np.float32),gy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT))
cv2.imwrite('vmask.jpg',(wgt/wgt.max()*255).astype(np.uint8))
