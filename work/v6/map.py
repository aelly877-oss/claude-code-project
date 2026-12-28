# 편집본 소리를 원본 3개 파일에서 찾아 컷 목록(EDL) 복원
import wave,numpy as np,json
def resample_poly(x,u,d): n=len(x)//d*d; return x[:n].astype(np.float64).reshape(-1,d).mean(1)
def rd(p):
    w=wave.open(p); return np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
R=4000
E=resample_poly(rd('src.wav'),1,4)
names=['C_174343','B_174238','A_174009']
S=[resample_poly(rd(f'/home/user/work/audio/{n}.wav'),1,4) for n in names]
cat=np.concatenate(S); starts=np.cumsum([0]+[len(s) for s in S])
N=1<<int(np.ceil(np.log2(len(cat)+R)))
F=np.fft.rfft(cat,N)
c2=np.concatenate([[0],np.cumsum(cat**2)])
L=int(0.6*R); res=[]
for k in range(0,len(E)-L,int(0.5*R)):
    ch=E[k:k+L]
    if np.sqrt((ch**2).mean())<0.004: continue
    cc=np.fft.irfft(F*np.conj(np.fft.rfft(ch,N)),N)[:len(cat)-L]
    en=np.sqrt(c2[L:L+len(cc)]-c2[:len(cc)])+1e-6
    sc=cc/en/np.linalg.norm(ch); j=int(np.argmax(sc))
    si=int(np.searchsorted(starts,j,side='right')-1)
    res.append((k/R,names[si],(j-starts[si])/R,float(sc[j])))
json.dump(res,open('anchors.json','w'))
print(len(res))
