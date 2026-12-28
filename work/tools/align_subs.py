# 교정한 자막 줄(subs/lines.txt) → 받아쓰기 단어 시간에 맞춰 정렬 → ASS
import json,wave,numpy as np,re,difflib
d=json.load(open('tr/final4.json'))
words=[w for s in d for w in s['words']]
wf=wave.open('audio/final4.wav'); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
hop=160; db=20*np.log10(np.sqrt((a[:len(a)//hop*hop].reshape(-1,hop)**2).mean(1))+1e-9)
voiced=db>np.percentile(db,20)+12
norm=lambda s: re.sub(r'[\s\.\,\?\!…~]','',s).lower()
W=[];WT=[]
for w in words:
    t=norm(w['w']); n=max(1,len(t))
    for i,c in enumerate(t):
        W.append(c); WT.append((w['s']+(w['e']-w['s'])*i/n, w['s']+(w['e']-w['s'])*(i+1)/n))
W=''.join(W)
items=[];card=None
for raw in open('subs/lines.txt'):
    raw=raw.rstrip('\n')
    if not raw: continue
    if raw.startswith('@'):
        n,t=raw[1:].split('|'); card={'num':n,'title':t,'lines':[]}; items.append(('card',card)); continue
    m=re.match(r'\[([\d.]+)-([\d.]+)\]\s*(.*)',raw); fixed=None
    if m: fixed=(float(m[1]),float(m[2])); raw=m[3]
    hidden=raw.startswith('~'); txt=raw.lstrip('~')
    txt=re.sub(r'(?<!\.)\.$','',txt.strip())
    it={'text':txt,'hidden':hidden,'fixed':fixed}
    if hidden and card is not None: card['lines'].append(it)
    else: card=None
    items.append(('line',it))
lines=[it for k,it in items if k=='line']
T='';own=[]
for i,it in enumerate(lines):
    if it['fixed']: continue
    t=norm(it['text']); T+=t; own+= [i]*len(t)
sm=difflib.SequenceMatcher(None,T,W,autojunk=False)
hit={}
for b in sm.get_matching_blocks():
    for k in range(b.size): hit.setdefault(own[b.a+k],[]).append(b.b+k)
def snap_on(s):
    k=int(s/0.01); lo,hi=max(0,k-15),k+20; on=np.where(voiced[lo:hi])[0]
    return (lo+on[0])*0.01 if len(on) else s
def snap_off(e):
    k=int(e/0.01); lo,hi=max(0,k-30),k+15; off=np.where(voiced[lo:hi])[0]
    return (lo+off[-1]+1)*0.01 if len(off) else e
miss=[]
for i,it in enumerate(lines):
    if it['fixed']: it['s'],it['e']=it['fixed']; continue
    h=hit.get(i)
    cov=len(h)/max(1,len(norm(it['text']))) if h else 0
    if cov<0.5: miss.append((i,it['text'],cov))
    if not h: it['s']=it['e']=None; continue
    it['s']=snap_on(WT[min(h)][0])-0.05; it['e']=snap_off(WT[max(h)][1])+0.12
# 빈 시간 보정(정렬 실패 시 앞뒤로 채움)
for i,it in enumerate(lines):
    if it['s'] is None: it['s']=lines[i-1]['e']; it['e']=lines[i+1]['s']
shown=[it for it in lines if not it['hidden']]
for x,y in zip(shown,shown[1:]):
    if x['e']>y['s']-0.02 or y['s']-x['e']<0.3: x['e']=y['s']-0.02
def ts(t):
    t=max(0,t); h=int(t//3600); m=int(t%3600//60); s=t%60
    return f"{h}:{m:02d}:{s:05.2f}"
hdr="""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Serif KR,62,&H00FFFFFF,&H00FFFFFF,&H30000000,&H70000000,-1,0,0,0,100,100,0,0,1,1.6,2.4,2,120,120,70,1
Style: Title,Noto Serif KR,76,&H00FFFFFF,&H00FFFFFF,&H30000000,&H70000000,-1,0,0,0,100,100,1,0,1,1.8,2.8,2,120,120,70,1
Style: Num,Noto Serif KR,36,&H00A5C3D9,&H00A5C3D9,&H30000000,&H70000000,-1,0,0,0,100,100,4,0,1,1.2,2.0,2,120,120,168,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
ev=[];srt=[];chap=[]
for k,x in items:
    pass
for k,x in [i for i in items if i[0]=='card']+[i for i in items if i[0]=='line']:
    if k=='card':
        s=min(l['s'] for l in x['lines']); e=max(l['e'] for l in x['lines'])+0.3
        nxt=[l['s'] for l in shown if l['s']>=s]; prv=[l for l in shown if l['s']<s]
        if nxt: e=min(e,nxt[0]-0.02)
        if prv and prv[-1]['e']>s-0.02: prv[-1]['e']=s-0.02
        ev.append(f"Dialogue: 1,{ts(s)},{ts(e)},Num,,0,0,0,,{{\\fad(250,250)}}{x['num']}")
        ev.append(f"Dialogue: 1,{ts(s)},{ts(e)},Title,,0,0,0,,{{\\fad(250,250)}}{x['title']}")
        chap.append((s,x['num'],x['title']))
    elif not x['hidden']:
        ev.append(f"Dialogue: 0,{ts(x['s'])},{ts(x['e'])},Default,,0,0,0,,{{\\fad(100,100)}}{x['text']}")
        srt.append((x['s'],x['e'],x['text']))
open('subs/final.ass','w').write(hdr+'\n'.join(ev)+'\n')
def st(t): return ts(t).replace('.',',')[:-0]
with open('subs/final.srt','w') as f:
    for i,(s,e,t) in enumerate(srt,1):
        f.write(f"{i}\n0{ts(s).replace('.',',')}0 --> 0{ts(e).replace('.',',')}0\n{t}\n\n")
json.dump(chap,open('subs/chapters.json','w'),ensure_ascii=False)
print('lines',len(lines),'shown',len(shown),'cards',chap)
print('weak align:',miss)
# 겹침/길이 검사
bad=[(x['text'],round(x['e']-x['s'],2)) for x in shown if x['e']-x['s']<0.5]
print('short(<0.5s):',bad)
