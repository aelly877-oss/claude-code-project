import json,numpy as np
plan=json.load(open('plan.json'))
order=['C_174343','B_174238','A_174009']
off={};t=0
for n in order: off[n]=t; t+=sum(e-s for s,e in plan[n])
def out_t(n,src):
    acc=off[n]
    for s,e in plan[n]:
        if src<s: return acc
        if src<=e: return acc+src-s
        acc+=e-s
    return acc
allm={}
for n in order:
    g=json.load(open(f'look/gz_{n}.json')); g=[x for x in g if 'yaw' in x]
    med=np.median([x['yaw'] for x in g]); medp=np.median([x['pitch'] for x in g])
    segs=json.load(open(f'tr/{n}.json'))
    for i,s in enumerate(segs):
        fr=[x for x in g if s['start']<=x['t']<=s['end']]
        if not fr: continue
        away=np.mean([abs(x['yaw']-med)>0.2 or abs(x['pitch']-medp)>0.18 for x in fr])
        closed=np.mean([x['eyes']==0 for x in fr])
        mid=(s['start']+s['end'])/2
        kept=any(a<=mid<=b for a,b in plan[n])
        allm[f'{n[0]}{i:03d}']=dict(away=round(float(away),2),closed=round(float(closed),2),kept=kept,dur=round(s['end']-s['start'],1),
            t=out_t(n,s['start']) if kept else None,text=s['text'].strip())
json.dump(allm,open('look/deliv.json','w'),ensure_ascii=False)
bad=[(k,v) for k,v in allm.items() if v['kept'] and v['dur']>=1.2 and (v['away']>=0.6 or v['closed']>=0.34)]
print(len(bad),'kept segments flagged of',sum(v['kept'] for v in allm.values()))
for k,v in bad:
    tt=v['t']; print(f"{int(tt//60)}:{int(tt%60):02d} {k} away{v['away']} closed{v['closed']} {v['text'][:40]}")
