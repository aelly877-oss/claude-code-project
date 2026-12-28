import json,wave,numpy as np
# keep ranges (file, start, end) in speaking order; drops are certain restarts/repeats
KEEP=[
 ('P',8.45,8.95,'hard'),
 ('P',8.90,29.03),          # intro (drop "여러분 왜" false start)
 ('P',60.10,79.16-0.01-1.95+0.01) if False else ('P',60.10,76.10),  # drop 29.0-60.1 unfinished first try
 ('P',79.85,87.20),         # 2nd "한 번이라도" (1st dropped)
 ('P',91.25,106.50),
 ('P',109.30,114.90),
 ('P',117.52,118.10,'hard'),
 ('P',118.05,128.00),        # 2nd "누가 나한테 부정적인 말" (1st dropped)
 ('P',132.30,135.39),       # 그래서 어떻게 감정적으로 거리를 두는지
 ('Q',104.72,106.40,'hard'),       # How to detach yourself from everything (AELLY pick: 5)
 ('P',155.05,163.70),       # 제가 정말 너무 중요하게 생각하는 detachment ... 말씀을 드리도록 하겠습니다
 ('P',201.95,212.80),       # 2nd "제가 만약에 경제적으로 독립을 못한다면"
 ('P',245.70,261.55),       # clean restart after "말이 너무 더듬거리네"
 ('P',267.55,290.90),       # 2nd "어떤 사람이 나를 너무 무시를"
 ('P',298.95,387.70),       # 3rd "가장 단단한 자존감"
 ('Q',142.30,147.50),       # 근데 제가 얘기하는 경우는 손절을 그냥 막 해달라는 게 아닙니다
 ('Q',150.70,156.80),       # 근데 이걸 누구를 손절을 바로 해야 된다거나 아무도 신경을 쓰라는 건 아닙니다
 ('Q',163.28,253.40),       # 2nd "어떤 사람을 만나든 간에" -> 첫 번째 ...
 ('Q',255.45,307.40),       # 2nd "억울한 일 아닙니까"
 ('Q',311.45,383.20),       # 2nd "돈이 될 필요도 없어요" ... 두 번째
 ('Q',386.60,403.35),       # 2nd "아니면은"
 ('Q',405.25,467.30),       # 2nd "판타지를 만들어버립니다"
 ('Q',484.55,563.9),        # restart "사람이 초반에" to end
]
FILES={'P':'P_173124','Q':'Q_173205'}
W={k:json.load(open(v+'.json')) for k,v in FILES.items()}
lev={}
for k,v in FILES.items():
    w=wave.open(v+'.wav'); a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
    n=len(a)//160; r=np.sqrt((a[:n*160].reshape(n,160)**2).mean(1)+1e-10); db=20*np.log10(r)
    lev[k]=(db,np.percentile(db,10))
def voiced(k,t):
    db,fl=lev[k]; i=int(t*100); return 0<=i<len(db) and db[i]>fl+9
chunks=[]
for item in KEEP:
    k,a,b=item[:3]
    if len(item)>3: chunks.append([k,a,b]); continue
    allw=[w for s in W[k] for w in s['words']]
    ws=[w for w in allw if a<=w['s']<b]
    grp=[[ws[0]]]
    for w in ws[1:]:
        if w['s']-grp[-1][-1]['e']>0.45: grp.append([w])
        else: grp[-1].append(w)
    for g in grp:
        s=g[0]['s']; e=g[-1]['e']
        prev=max([w['e'] for w in allw if w['e']<=g[0]['s']+0.01]+[0]); nxt=min([w['s'] for w in allw if w['s']>=g[-1]['e']-0.01 and w is not g[-1]]+[1e9])
        s=max(a,s-0.06); 
        # start: move back while voiced (max 0.25)
        t=s
        while t>s-0.25 and voiced(k,t-0.01): t-=0.01
        s=max(t-0.04,prev+0.03,a)
        # end: extend while voiced (max 0.45), then +0.08 breath
        t=e
        while t<e+0.45 and voiced(k,t): t+=0.01
        e=min(b+0.4,t+0.10,nxt-0.03)
        chunks.append([k,round(s,2),round(e,2)])
# merge overlaps / tiny gaps inside same file
out=[]
for c in chunks:
    if out and out[-1][0]==c[0] and c[1]-out[-1][2]<0.30 and c[1]>=out[-1][1]:
        out[-1][2]=max(out[-1][2],c[2])
    else: out.append(c)
json.dump(out,open('cut1.json','w'))
tot=sum(e-s for _,s,e in out); print(len(out),'chunks',round(tot,1),'s',f"{int(tot//60)}:{int(tot%60):02d}")
gaps=[out[i+1][1]-out[i][2] for i in range(len(out)-1) if out[i][0]==out[i+1][0]]
print('orig gaps removed (s):',round(sum(g for g in gaps if g>0),1))
