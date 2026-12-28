import json
S=json.load(open('map_edl2.json')); W=json.load(open('words_v6b.json'))
out=[]
for w in W:
    m=(w['s']+w['e'])/2
    seg=[s for s in S if s['bs']-0.02<=m<s['be']+0.02]
    if not seg: continue
    s=seg[0]
    ns=max(s['ns'],w['s']-s['off']); ne=min(s['ne'],w['e']-s['off'])
    # if word extends past segment end into next contiguous segment, keep its full end
    out.append(dict(w=w['w'],s=round(ns,3),e=round(ne,3),g=w['g'],bs=w['s']))
json.dump(out,open('words_new.json','w'),ensure_ascii=False)
print(len(W),'->',len(out))
line=[];t0=0
for i,w in enumerate(out):
    if not line: t0=w['s']
    line.append(w['w'])
    nx=out[i+1] if i+1<len(out) else None
    if nx is None or nx['s']-w['e']>0.3 or nx['g']!=w['g']:
        print(f"{int(t0//60)}:{t0%60:05.2f} {' '.join(line)}"); line=[]
