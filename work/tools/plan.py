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
 'C_174343':dict(drop=rng('0,2,9,14-19,32,33,37,44,48,49,53-57,59-81,89,90,93,105,111,112,117,124,130-132,137,138,146-153'),extra=[]),
 'B_174238':dict(drop=rng('6,7,30,54,55,80,94'),extra=[(91.2,104.9)]),
 'A_174009':dict(drop=rng('39-41,54,55,59,97,102,103,108,138-141'),extra=[(266.45,268.6)]),
}
PRE,POST,MAXSIL,KEEPSIL_A,KEEPSIL_B=0.08,0.16,0.35,0.16,0.08
EMPH={'C_174343':[101,123,129],'B_174238':[99,102,110,113,128],'A_174009':[12,34,67,126]}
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
# 수동 경계 보정 (AELLY 피드백 2026-12-15): "드레이너라고 해서" 첫 시도 끝 '서'가 잘리고 재시도의 '서'가 섞이던 곳
def setspan(name,old_s,new_s=None,new_e=None):
    for sp in plan[name]:
        if abs(sp[0]-old_s)<0.3:
            if new_s is not None: sp[0]=round(round(new_s*30)/30,4)
            if new_e is not None: sp[1]=round(round(new_e*30)/30,4)
            return
    print('manual fix skipped (auto handled?)',name,old_s)
setspan('C_174343',58.23,new_e=61.20)
setspan('C_174343',63.47,new_s=63.73)
setspan('C_174343',448.43,new_e=450.03)
setspan('C_174343',451.63,new_s=451.83)
# 말 다시 시작한 조각 정리 (AELLY 2026-12-15): "그리고 이 사람 / 그리고 이런 사람은 만났을" → "그리고 이런 사람은 어차피"
plan['C_174343']=[x for x in plan['C_174343'] if not (387<x[0]<390)]+[[388.7,390.7667]]
plan['C_174343'].sort()
setspan('C_174343',392.87,new_s=392.45)
# "옛날의 코워커"의 '커'가 잘리던 곳
setspan('C_174343',421.13,new_e=426.9667)
# 명언은 한 번씩만 (2026-12-21 사양: 명언 최대 2개). 세네카 = 3번째 시도, 니체 = 1번째 시도 (음성 인식상 가장 또렷)
plan['B_174238']=[x for x in plan['B_174238'] if not (86.3<x[0]<100.5)]
for x in plan['B_174238']:
    if abs(x[0]-100.6667)<0.02: x[0]=100.5
plan['A_174009']=[x for x in plan['A_174009'] if not (326<x[0]<353)]+[[327.7333,331.4333],[348.7333,353.1]]
plan['A_174009'].sort()
plan['A_174009'][-1][1]+=1.0
json.dump(plan,open('plan.json','w'),indent=0)
print('total',round(sum(e-s for v in plan.values() for s,e in v)/60,2),'min')
