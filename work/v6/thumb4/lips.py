import cv2,numpy as np,sys
src,base,out,FULL,PINK=sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),float(sys.argv[5])
im=cv2.imread(src); H,W=im.shape[:2]
gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
cx,cy=574,358            # mouth centre (lip line), thumbnail coords
# 1) lower lip a little fuller: push the lower edge down by up to FULL px
bump=np.exp(-(((gx-cx)/22)**2+((gy-373)/7)**2))
up=np.clip((gy-cy)/4,0,1)  # only below the lip line
im2=cv2.remap(im,gx,(gy-FULL*bump*up).astype(np.float32),cv2.INTER_CUBIC)
# 2) lips mask from colour (redder than skin) inside a small mouth ellipse
E=np.zeros((H,W),np.float32); cv2.ellipse(E,(cx,cy+1),(40,22),0,0,360,1,-1)
lab=cv2.cvtColor(im2,cv2.COLOR_BGR2LAB).astype(np.float32)
skin=np.median(lab[...,1][(E==0)&(np.abs(gx-cx)<60)&(np.abs(gy-cy)<40)])
L=np.clip((lab[...,1]-skin-3)/6,0,1)*E
L=cv2.GaussianBlur(L,(0,0),1.5)
cv2.imwrite('lipmask.png',(L*255).astype(np.uint8))
# 3) soft pink: more a*, a bit less b* (less orange), a touch brighter
lab[...,1]+=PINK*6*L; lab[...,2]-=PINK*4*L; lab[...,0]+=PINK*2*L
im3=cv2.cvtColor(np.clip(lab,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR)
# only the mouth area changes
M=np.zeros((H,W),np.float32); cv2.ellipse(M,(cx,cy+3),(50,30),0,0,360,1,-1); M=cv2.GaussianBlur(M,(0,0),4)*M
b=cv2.imread(src)
res=(b*(1-M[...,None])+im3*M[...,None]).round().astype(np.uint8)
# whole result only inside the face (wall, hand, mic stay original)
base=cv2.imread(base)
det=cv2.FaceDetectorYN.create('/root/.cache/huggingface/hub/models--opencv--face_detection_yunet/snapshots/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx',"",(W,H),0.6)
_,f=det.detect(base); x,y,w,h=f[0][:4]
F=np.zeros((H,W),np.float32); cv2.ellipse(F,(int(x+w/2),int(y+h*0.52)),(int(w*0.5),int(h*0.6)),0,0,360,1,-1); F=cv2.GaussianBlur(F,(0,0),6)*F
fin=(base*(1-F[...,None])+res*F[...,None]).round().astype(np.uint8)
# left fold: lift shadow along the line from left nose wing to left mouth corner
lab=cv2.cvtColor(fin,cv2.COLOR_BGR2LAB).astype(np.float32)
st=np.zeros((H,W),np.float32); cv2.line(st,(541,321),(533,362),1,9); st=cv2.GaussianBlur(st,(0,0),3)
Lb=cv2.GaussianBlur(lab[...,0],(0,0),9); lab[...,0]+=1.4*st*np.clip(Lb-lab[...,0],0,None)
fin2=cv2.cvtColor(np.clip(lab,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR)
fin=np.where((st>0.01)[...,None],fin2,fin)
# never brighten hair at the jaw edge (it makes the face look wider)
bl=cv2.cvtColor(base,cv2.COLOR_BGR2LAB)[...,0].astype(int)
hair=((bl<75)&(gy>330)&(np.abs(gx-cx)>40)).astype(np.float32); hair=cv2.GaussianBlur(cv2.dilate(hair,np.ones((3,3))),(0,0),1)
fin=(fin*(1-hair[...,None])+base*hair[...,None]).round().astype(np.uint8)
cv2.imwrite(out,fin)
d=np.abs(base.astype(int)-fin.astype(int)).sum(2); ys,xs=np.where(d>0); print('changed box',xs.min(),xs.max(),ys.min(),ys.max())
