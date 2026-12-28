# map each 20ms frame of the new edit to a time in v6b (clean base) by audio matching
import numpy as np,wave,json,sys
def rd(p):
    w=wave.open(p); x=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768; return x
A=rd('../v6/new16.wav'); N=rd('a16.wav')
H=160 # 10ms
def feat(x):
    n=len(x)//H; f=np.log(np.sqrt((x[:n*H].reshape(n,H)**2).mean(1))+1e-4); return f
fa=feat(A); fn=feat(N)
# block matching: blocks of 1.0s in new, search in base with fft correlation of raw audio
W=16000; hop=8000
res=[]
prev=0.0
for s in range(0,len(N)-W,hop):
    b=N[s:s+W]
    if np.sqrt((b**2).mean())<0.003: res.append((s/16000,None,0)); continue
    # search window around predicted offset: base time = new time + d, d in [prev-5, prev+60]
    lo=max(0,int(s+(prev-5)*16000)); hi=min(len(A),int(s+(prev+60)*16000)+W)
    seg=A[lo:hi]
    if len(seg)<W: res.append((s/16000,None,0)); continue
    L=1<<int(np.ceil(np.log2(len(seg)+W)))
    c=np.fft.irfft(np.fft.rfft(seg,L)*np.conj(np.fft.rfft(b,L)),L)[:len(seg)-W+1]
    e=np.sqrt(np.convolve(seg**2,np.ones(W),'valid'))*np.sqrt((b**2).sum())+1e-9
    nc=c/e; k=int(np.argmax(nc)); off=(lo+k-s)/16000
    res.append((s/16000,off,float(nc[k])))
    if nc[k]>0.8: prev=off
json.dump(res,open('blocks.json','w'))
for r in res: 
    if r[1] is None or r[2]<0.8: print('LOW',r)
offs=[round(r[1],3) for r in res if r[1] is not None and r[2]>0.8]
import collections
print(len(res), collections.Counter(offs).most_common(5))
