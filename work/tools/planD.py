import json,wave,numpy as np
FPS=30
def rng(a):
    out=[]
    for x in a.split(','):
        if '-' in x:
            p,q=x.split('-'); out+=list(range(int(p),int(q)+1))
        else: out.append(int(x))
    return set(out)
# drop lists (segment indices) and manual extra keep ranges
SPEC={
 'D_first':dict(drop=rng('0,3,4,7,8,9,13,16-20,36,37,40,43,52,59,63,64,67,70,71,96,97,109,117,121,135,138,151,152,153,164,165'),extra=[(116.0,118.35),(536.2,540.1)]),
}
PRE,POST,MAXSIL,KEEPSIL_A,KEEPSIL_B=0.08,0.16,0.35,0.16,0.08
EMPH={'D_first':[75,107,116,134,150]}
EPRE=0.40
plan={}
for name,sp in SPEC.items():
    segs=json.load(open(f'tr/{name}.json'))
    wf=wave.open(f'audio/{name}.wav'); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
    hop=320 # 20ms
    n=len(a)//hop
    db=20*np.log10(np.sqrt((a[:n*hop].reshape(n,hop)**2).mean(1))+1e-9)
    thr=np.percentile(db,30)+10
    voiced=db>thr
    h2=160; n2=len(a)//h2
    db2=20*np.log10(np.sqrt((a[:n2*h2].reshape(n2,h2)**2).mean(1))+1e-9)
    quiet=np.percentile(db2,20)+7   # 방 소음 근처 = 말끝이 다 사라진 지점
    def tail(t,limit):   # t에서 앞으로 걸어가며 말끝이 완전히 사그라든 지점 찾기
        k=int(t/0.01); lim=int(min(limit,t+0.8)/0.01)
        while k<lim and db2[k:k+2].max()>quiet: k+=1
        return min(k*0.01+0.07,limit)
    def onset(t,limit):  # t에서 뒤로 걸어가며 첫소리가 시작되는 지점 찾기
        k=int(t/0.01); lim=int(max(limit,t-0.4)/0.01)
        while k>lim and db2[k-2:k].max()>quiet: k-=1
        return max(k*0.01-0.05,limit)
    def dip(t0,t1):      # 두 말 사이 가장 조용한 지점 (재시도와 붙어 있을 때 경계)
        k0,k1=int(t0/0.01),int(t1/0.01)
        if k1<=k0: return t0
        return (k0+int(np.argmin(db2[k0:k1])))*0.01
    # spans from kept segments
    spans=[(s['start'],s['end']) for i,s in enumerate(segs) if i not in sp['drop']]+sp['extra']
    et=[segs[i]['start'] for i in EMPH.get(name,[])]
    def isemph(t): return any(x-0.5<=t<=x+0.6 for x in et)
    spans.sort()
    # merge overlapping / close spans (gap<0.6 → contiguous in source)
    merged=[]
    for s,e in spans:
        if merged and s-merged[-1][1]<0.6: merged[-1][1]=max(merged[-1][1],e)
        else: merged.append([s,e])
    out=[]
    for s,e in merged:
        # extend to real speech edges using energy
        fs,fe=int(s/0.02),int(e/0.02)
        # search onset: from fs-15 frames forward to first voiced; offset: last voiced before fe+20
        dropped=[(x['start'],x['end']) for i,x in enumerate(segs) if i in sp['drop']]
        lo_t=max([dip(de-0.1,de+0.45) for ds,de in dropped if de<=s+0.05]+[s-0.3])
        hi_t=min([dip(ds-0.2,ds+0.3) for ds,de in dropped if ds>=e-0.05]+[e+0.8])
        lo=max(0,int(max(lo_t,s-0.3)/0.02)); hi=min(n,int(min(hi_t,e+0.5)/0.02))
        idx=np.where(voiced[lo:hi])[0]
        if len(idx)==0: continue
        vs=(lo+idx[0])*0.02; ve=(lo+idx[-1]+1)*0.02
        s2=min(onset(vs,lo_t),vs-(EPRE if isemph(vs) else PRE)); s2=max(s2,lo_t); e2=max(tail(ve,hi_t),min(hi_t,ve+POST))
        # compress internal silences
        cur=s2; f=int(vs/0.02)
        run=None
        pieces=[]
        for k in range(int(vs/0.02),int(ve/0.02)):
            if not voiced[k]:
                if run is None: run=k
            else:
                if run is not None and (k-run)*0.02>MAXSIL:
                    pieces.append((cur, max(tail(run*0.02,k*0.02-0.1),run*0.02+KEEPSIL_A))); cur=min(onset(k*0.02,run*0.02+0.2),k*0.02-(EPRE if isemph(k*0.02) else KEEPSIL_B))
                run=None
        pieces.append((cur,e2))
        out+=pieces
    # snap to frames, drop tiny
    snapped=[]
    for s,e in out:
        s=round(s*FPS)/FPS; e=round(e*FPS)/FPS
        if e-s>=2/FPS:
            if snapped and s<=snapped[-1][1]: snapped[-1][1]=max(e,snapped[-1][1])
            else: snapped.append([s,e])
    plan[name]=snapped
    tot=sum(e-s for s,e in snapped)
    print(name,len(snapped),'spans',round(tot,1),'s', 'of', round(len(a)/16000,1))
# last outro: +1s tail
for sp in plan['D_first']:
    if abs(sp[1]-150.8667)<0.05: sp[1]=151.1  # '직감'의 '감'까지 살림
# 인트로 "다섯 가지 말씀을" 세 번 → 끝까지 말한 마지막 시도만
plan['D_first']=[sp for sp in plan['D_first'] if not (9.0<sp[0]<9.2)]
for sp in plan['D_first']:
    if abs(sp[0]-12.7333)<0.05: sp[0]=12.6667
for sp in plan['D_first']:
    if abs(sp[0]-528.6333)<0.05: sp[0]=531.0333  # "근데 제가 여기서 말씀드리는" 첫 시도 빼기
plan['D_first'][-1][1]=min(plan['D_first'][-1][1]+1.0,600.0)
json.dump(plan,open('planD.json','w'),indent=0)
print('total',round(sum(e-s for v in plan.values() for s,e in v)/60,2),'min')
