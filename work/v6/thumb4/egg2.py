import cv2,numpy as np,sys
src,out,S=sys.argv[1],sys.argv[2],float(sys.argv[3])
im=cv2.imread(src); H,W=im.shape[:2]
Z=lambda p:(int(p[0]/2+380),int(p[1]/2+150))   # grid-zoom coords -> thumbnail coords
poly=np.array([Z(p) for p in [(235,190),(655,190),(655,330),(592,425),(505,448),(470,420),(360,372),(300,366),(245,356)]])
M=np.zeros((H,W),np.float32); cv2.fillPoly(M,[poly],1)
F=cv2.GaussianBlur(M,(0,0),9)*M            # field fades to 0 before the polygon edge
cx,top,bot=Z((420,0))[0],Z((0,190))[1],Z((0,445))[1]
gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
t=np.clip((gy-top)/(bot-top),0,1); vy=np.sin(t*np.pi*0.85)**1.3
dx=S*(gx-cx)*vy*F; dy=S*0.5*(gy-top)*t**2*F
warp=cv2.remap(im,(gx+dx).astype(np.float32),(gy+dy).astype(np.float32),cv2.INTER_CUBIC)
res=np.where((M>0)[...,None],warp,im)
cv2.imwrite(out,res)
