import json,numpy as np,wave
def rd(p):
    w=wave.open(p); return np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
A=rd('../v6/new16.wav'); N=rd('a16.wav')
segs=json.load(open('map_edl.json'))
W=4000; H=2000
cands=set(int(round(s['off']*16000)) for s in segs)
# fine search around each coarse segment's offset +-3s
def coarse_off(t):
    for s in segs:
        if s['ns']<=t<s['ne']: return s['off']
    return segs[-1]['off']
for a in range(0,len(N)-W,H):
    b=N[a:a+W]
    if np.sqrt((b**2).mean())<0.02: continue
    o=int(round(coarse_off(a/16000)*16000))
    lo=max(0,a+o-48000); seg=A[lo:a+o+48000+W]
    L=1<<int(np.ceil(np.log2(len(seg)+W)))
    c=np.fft.irfft(np.fft.rfft(seg,L)*np.conj(np.fft.rfft(b,L)),L)[:len(seg)-W+1]
    e=np.sqrt(np.convolve(seg**2,np.ones(W),'valid'))*np.sqrt((b**2).sum())+1e-9
    k=int(np.argmax(c/e))
    if (c/e)[k]>0.9: cands.add(lo+k-a)
# cluster candidates within 3 samples
cs=sorted(cands); cl=[]
for c in cs:
    if cl and c-cl[-1][-1]<=3: cl[-1].append(c)
    else: cl.append([c])
C=np.array([int(np.median(x)) for x in cl])
print('cands',len(C)); np.save('C.npy',C)
F=160; nF=len(N)//F
# frame error for each candidate
E=np.zeros((len(C),nF),np.float32)
for i,o in enumerate(C):
    x=np.zeros(nF*F,np.float32); s0=max(0,-o); src=A[max(0,o):max(0,o)+nF*F-s0]
    x[s0:s0+len(src)]=src
    E[i]=((N[:nF*F]-x)**2).reshape(nF,F).sum(1)
# DP: monotone nondecreasing candidate index, switch penalty
pen=0.02*np.median(E.min(0)[E.min(0)>0])*50+1e-4
D=E[:,0].copy(); BP=np.zeros((len(C),nF),np.int32)
for t in range(1,nF):
    # best of staying or coming from any lower index (prefix min)
    pm=np.minimum.accumulate(D); arg=np.zeros(len(C),np.int32)
    best=np.inf;bi=0
    for i in range(len(C)):
        if D[i]<best: best=D[i];bi=i
        arg[i]=bi
    stay=D; jump=pm+pen
    choose=np.where(stay<=jump,np.arange(len(C)),arg)
    D=np.minimum(stay,jump)+E[:,t]; BP[:,t]=choose
i=int(np.argmin(D)); path=np.zeros(nF,np.int32)
for t in range(nF-1,-1,-1):
    path[t]=i; i=BP[i,t]
out=[]; st=0
for t in range(1,nF+1):
    if t==nF or path[t]!=path[st]:
        out.append(dict(ns=st*F/16000,ne=(t*F if t<nF else len(N))/16000,off=float(C[path[st]])/16000)); st=t
for s in out:
    a=int(s['ns']*16000);b=int(s['ne']*16000);o=int(round(s['off']*16000))
    aa=max(a,-o); s['rel']=float(((N[aa:b]-A[aa+o:b+o])**2).mean()/((N[aa:b]**2).mean()+1e-9)) if b>aa else 0.0; s['bs']=s['ns']+s['off']; s['be']=s['ne']+s['off']
json.dump(out,open('map_edl2.json','w'),indent=0)
print('segments',len(out))
for s in out:
    if s['rel']>0.05 or s['ne']-s['ns']<0.15: print(round(s['ns'],2),round(s['ne'],2),round(s['off'],3),round(s['rel'],3))
