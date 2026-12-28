import cv2,numpy as np,json
M='/root/.cache/huggingface/hub/models--opencv--face_detection_yunet/snapshots/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx'
det=cv2.FaceDetectorYN.create(M,"",(960,540),0.6)
eye=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_eye.xml')
cap=cv2.VideoCapture('/home/user/work/v11/base.mp4'); fps=cap.get(5); step=6
res=[];i=0
while cap.grab():
    if i%step==0:
        _,fr=cap.retrieve(); sm=cv2.resize(fr,(960,540)); _,f=det.detect(sm)
        if f is not None and len(f):
            f=f[np.argmax(f[:,2]*f[:,3])]*2
            x,y,w,h=f[:4]; re,le,nose,ml,mr=f[4:6],f[6:8],f[8:10],f[10:12],f[12:14]
            ed=np.linalg.norm(le-re); mid=(le+re)/2
            g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
            fc=g[int(y):int(y+h),int(x):int(x+w)]
            sharp=cv2.Laplacian(fc,cv2.CV_64F).var() if fc.size else 0
            opens=0
            for e in (re,le):
                s=ed*0.45; p=g[int(e[1]-s*.7):int(e[1]+s*.7),int(e[0]-s):int(e[0]+s)]
                if p.size: opens+=len(eye.detectMultiScale(p,1.05,3,minSize=(int(s*.5),int(s*.3))))>0
            mc=(ml+mr)/2; mw=np.linalg.norm(mr-ml)
            mp=g[int(mc[1]-mw*.25):int(mc[1]+mw*.35),int(mc[0]-mw*.3):int(mc[0]+mw*.3)]
            dark=float((mp<60).mean()) if mp.size else 1
            res.append(dict(t=round(i/fps,2),yaw=float((nose[0]-mid[0])/ed),pitch=float((nose[1]-mid[1])/ed),eyes=opens,sharp=float(sharp),dark=dark,w=float(w)))
    i+=1
json.dump(res,open('scan.json','w')); print(len(res))
