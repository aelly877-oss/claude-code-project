import cv2,numpy as np,json,sys
src=sys.argv[1]; out=sys.argv[2]; fps_s=float(sys.argv[3]) if len(sys.argv)>3 else 3
M='/root/.cache/huggingface/hub/models--opencv--face_detection_yunet/snapshots/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx'
det=cv2.FaceDetectorYN.create(M,"",(960,540),0.6)
eye=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_eye.xml')
cap=cv2.VideoCapture(src); fps=cap.get(cv2.CAP_PROP_FPS); step=max(1,round(fps/fps_s))
res=[];i=0
while True:
    ok=cap.grab()
    if not ok: break
    if i%step==0:
        ok,fr=cap.retrieve()
        if fr.shape[0]>fr.shape[1]: fr=cv2.rotate(fr,cv2.ROTATE_90_COUNTERCLOCKWISE)
        sm=cv2.resize(fr,(960,540))
        _,f=det.detect(sm)
        r={'t':round(i/fps,2)}
        if f is not None and len(f):
            f=f[np.argmax(f[:,2]*f[:,3])]
            x,y,w,h=f[:4]; re=f[4:6]; le=f[6:8]; nose=f[8:10]
            ed=np.linalg.norm(le-re); mid=(le+re)/2
            r['yaw']=round(float((nose[0]-mid[0])/ed),3)
            r['pitch']=round(float((nose[1]-mid[1])/ed),3)
            g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY); sc=fr.shape[1]/960
            opens=0
            for e in (re,le):
                cx,cy=e*sc; s=ed*sc*0.45
                p=g[int(cy-s*0.7):int(cy+s*0.7),int(cx-s):int(cx+s)]
                if p.size:
                    d=eye.detectMultiScale(p,1.05,3,minSize=(int(s*0.5),int(s*0.3)))
                    opens+=len(d)>0
            r['eyes']=opens; r['size']=round(float(w),1)
        res.append(r)
    i+=1
json.dump(res,open(out,'w'))
print(len(res))
