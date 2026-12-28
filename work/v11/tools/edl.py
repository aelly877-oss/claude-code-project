import json,numpy as np,wave
def rd(p):
    w=wave.open(p); return np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
A=rd('../v6/new16.wav'); N=rd('a16.wav')
B=json.load(open('blocks.json'))
good=[(t,o) for t,o,c in B if o is not None and c>0.9]
# cluster consecutive
pl=[]
for t,o in good:
    if pl and abs(pl[-1]['o']-o)<0.004: pl[-1]['t1']=t; pl[-1]['n']+=1
    else: pl.append(dict(o=o,t0=t,t1=t,n=1))
# merge plateaus with same offset separated by low blocks
m=[]
for p in pl:
    if m and abs(m[-1]['o']-p['o'])<0.004: m[-1]['t1']=p['t1']; m[-1]['n']+=p['n']
    else: m.append(p)
pl=m
# refine offset to sample
for p in pl:
    s=int(p['t0']*16000); e=int((p['t1']+1)*16000); off=int(round(p['o']*16000))
    best=None
    for d in range(-40,41):
        a=A[s+off+d:e+off+d]; n=N[s:e]
        if len(a)!=len(n): continue
        err=((a-n)**2).mean()
        if best is None or err<best[0]: best=(err,d)
    p['os']=off+best[1]; p['err']=float(best[0])
# find cut points between consecutive plateaus
F=160
def ferr(off,a,b):
    # per-frame squared error for new samples [a,b) with offset off
    n=N[a:b]; x=A[a+off:b+off]
    if len(x)<len(n): x=np.pad(x,(0,len(n)-len(x)),constant_values=1)
    k=len(n)//F; return ((n[:k*F]-x[:k*F])**2).reshape(k,F).sum(1)
segs=[]; start=0
for i in range(len(pl)-1):
    p,q=pl[i],pl[i+1]
    a=int(p['t1']*16000); b=int((q['t0']+1)*16000)
    e1=ferr(p['os'],a,b); e2=ferr(q['os'],a,b)
    c1=np.concatenate([[0],np.cumsum(e1)]); c2=np.concatenate([[0],np.cumsum(e2)])
    tot=[c1[k]+(c2[-1]-c2[k]) for k in range(len(e1)+1)]
    k=int(np.argmin(tot)); cut=a+k*F
    # refine to sample within the frame
    segs.append(dict(ns=start/16000,ne=cut/16000,off=p['os']/16000,err=p['err']))
    start=cut
segs.append(dict(ns=start/16000,ne=len(N)/16000,off=pl[-1]['os']/16000,err=pl[-1]['err']))
for s in segs: s['bs']=s['ns']+s['off']; s['be']=s['ne']+s['off']
pass
print(len(pl),'segments',len(segs))
# verify residual error per segment
bad=0
for s in segs:
    a=int(s['ns']*16000); b=int(s['ne']*16000); o=int(round(s['off']*16000))
    r=((N[a:b]-A[a+o:b+o])**2).mean()/((N[a:b]**2).mean()+1e-9)
    s['rel']=float(r)
    if r>0.05: bad+=1; print('BAD',round(s['ns'],2),round(s['ne'],2),round(s['off'],3),round(r,3))
print('bad',bad, 'durations<0.3:',[ (round(s['ns'],2),round(s['ne']-s['ns'],2)) for s in segs if s['ne']-s['ns']<0.3])
json.dump(segs,open('map_edl.json','w'),indent=0)
