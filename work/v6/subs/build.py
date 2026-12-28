# 말 자막(B) + 항목 제목(A) — AELLY 숏폼 확정 사양 (Pretendard, 효과 없음)
import json,re,wave,numpy as np,sys
D='/home/user/work/v6/'
SZ_B=float(sys.argv[1]) if len(sys.argv)>1 else 66.8   # ASS 크기 (글자 em 56px)
SZ_N=SZ_B*30/56; SZ_T=SZ_B*62/56
DY_B=float(sys.argv[2]) if len(sys.argv)>2 else 0      # 글자 윗선 보정
DY_N=float(sys.argv[3]) if len(sys.argv)>3 else 0
DY_T=float(sys.argv[4]) if len(sys.argv)>4 else 0
W=[dict(w,g=i) for i,s in enumerate(json.load(open(D+'tr_new.json'))) for w in s['words']]
def rng(a,b): return lambda w: a<=w['s']<b
cut=[rng(491.9,500.0),rng(521.5,524.45),rng(372.7,374.05)]
W=[w for w in W if not any(f(w) for f in cut)]
add=[('긍정적인',492.00,492.90),('영향이',492.90,493.28),('하나도',493.28,493.54),('없습니다',493.54,493.88),
 ('Number',493.98,494.38),('5,',494.40,494.84),('last',494.92,495.28),('but',495.28,495.48),('not',495.48,495.62),('least',495.62,495.95),
 ('겸손하지',496.46,497.14),('않은',497.14,497.42),('사람입니다.',497.42,498.06),('겸손하지',498.06,498.72),('않은',498.72,498.90),('사람이라고',498.90,499.38),('하는',499.38,499.56),('경우는',499.56,499.98),
 ('The',521.60,522.30),('snake',522.30,522.62),('that',522.62,522.78),('cannot',522.78,523.22),('shed',523.22,523.52),('its',523.52,523.70),('skin',523.70,523.92),('perishes.',523.92,524.54),
 ('오케이?',372.86,373.20),('Number',373.26,373.70),('4',373.70,374.02),('오케이?',622.21,622.50)]
def gid(b):
    return 'n5' if 493.9<=b<496 else 'k5' if 496.4<=b<498.05 else 'k5b' if 498.05<=b<500 else 'q' if 521<b<525 else 'ok' if b<373.25 and b>372 else 'n4' if 373.2<b<374.1 else 'ok2' if b>622 else 'p'
W+= [dict(w=a,s=b,e=c,g=gid(b)) for a,b,c in add]
W=[w for w in W if not (621.9<w['s']<622.5 and w['w'].strip().startswith('오케이')) or w in W[-1:]]
W.sort(key=lambda w:w['s'])
# 받아쓰기 오류 교정 (말은 그대로)
FIX={'깃발리는':'기 빨리는','없애드리는':'없애버리는','갈가먹게':'갉아먹게','거래를':'거리를','끼어낸다고':'끼얹는다고',
 '까스를':'가스를','라이프사일':'라이프스타일','퍼스넬리티':'퍼스널리티','number':'Number','his':'its','three':'3',
 '세우해':'세이브해'}
out=[]
for i,w in enumerate(W):
    t=w['w'].strip()
    if not t: continue
    core=re.sub(r'[\.\,\?\!]+$','',t); tail=t[len(core):]
    if core in FIX: t=FIX[core]+tail
    out.append(dict(w=t,s=w['s'],e=w['e'],g=w['g']))
W=out
def join_pair(a,b,new):
    for i in range(len(W)-1):
        if re.sub(r'\W','',W[i]['w'])==a and re.sub(r'\W','',W[i+1]['w'])==b:
            W[i]['w']=new; W[i]['e']=W[i+1]['e']; del W[i+1]; return True
    return False
join_pair('라이프','스타일을','라이프스타일을'); join_pair('라이프','스타일','라이프스타일')
join_pair('좋아야','되는데','좋아하는데')
join_pair('에너지','드레이너라고','Energy Drainer라고'); join_pair('에너지','드레이너는','Energy Drainer는')
for i,w in enumerate(W):
    if 524<w['s']<525.2 and w['w']=='이미': w['w']='이게'
    if 524<w['s']<528 and re.sub(r'\W','',w['w'])=='받는': w['w']='벗는'
    if 309.2<w['s']<309.9 and w['w']=='지금에서': w['w']='지금에서야'
# 알아듣지 못한 곳 → 자막 비움
W=[w for w in W if not (467.9<w['s']<469.7)]
W+=[dict(w=a,s=x,e=y,g='ani') for a,x,y in [('그때',467.94,468.44),('너무',468.44,468.84),('아니꼬운',468.84,469.44),('거예요.',469.44,469.66)]]
W.sort(key=lambda w:w['s'])
for w in W:
    if 622.1<w['s']<622.7 and w['w']=='계속': w['s'],w['e']=622.60,623.16
W.sort(key=lambda w:w['s'])
# 소리 에너지로 시작/끝 맞추기
wf=wave.open(D+'new16.wav'); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
hop=160; db=20*np.log10(np.sqrt((a[:len(a)//hop*hop].reshape(-1,hop)**2).mean(1))+1e-9)
voiced=db>np.percentile(db,20)+12
def snap_on(s):
    k=int(s/0.01); on=np.where(voiced[max(0,k-12):k+15])[0]
    return (max(0,k-12)+on[0])*0.01 if len(on) else s
def snap_off(e):
    k=int(e/0.01); lo=max(0,k-25); off=np.where(voiced[lo:k+12])[0]
    return (lo+off[-1]+1)*0.01 if len(off) else e
# ★ 강제 정렬로 단어 시간 다시 재기
sys.path.insert(0,D+'subs'); import fa
E=np.load(D+'subs/emis.npy')
ok,tot=fa.refine(W,E,voiced)
print('aligned groups',ok,'/',tot)
diffs=[(w['s2']-w['s'],w['e2']-w['e']) for w in W if 's2' in w]
print('start shift median/p90 %.3f %.3f | end shift median/p90 %.3f %.3f'%(np.median([abs(x) for x,_ in diffs]),np.percentile([abs(x) for x,_ in diffs],90),np.median([abs(y) for _,y in diffs]),np.percentile([abs(y) for _,y in diffs],90)))
for w in W:
    if 's2' in w: w['s'],w['e']=w['s2'],w['e2']; w['fa']=1
# 항목 제목
CARDS=[('01','만나고 오면 기가 빠지는 사람',4.2),('02','성장이 멈춘 사람',106.5),('03','잘되는 걸 기뻐하지 못하는 사람',224.7),
 ('04','세상의 룰에서 벗어나지 않는 사람',373.2),('05','항상 자기가 옳다고 생각하는 사람',493.9),('06','싸우지 말고, 거리를 두세요',588.0)]
# 끊는 곳: 0.3초 넘는 쉼 / 문장 끝 / 제목 시작
starts=[c[2] for c in CARDS]
groups=[];g=[]
for i,w in enumerate(W):
    if g and (any(g[-1]['s']<c<=w['s'] for c in starts)): groups.append(g); g=[]
    g.append(w)
    nxt=W[i+1] if i+1<len(W) else None
    if nxt is None or nxt['g']!=w['g'] or nxt['s']-w['e']>0.3 or re.search(r'[\.\?\!]$',w['w']): groups.append(g); g=[]
if g: groups.append(g)
END=('요','다','고','데','서','면','는','지','죠','게','도','을','를','은','가','이','야','어','해')
NOB={'다른','좋은','큰','많은','새로운','어느','모든','할','수','그렇게','어떤','다섯','한','두','세','네','이','그','저','어떤','이런','그런','너무','정말','굉장히','가장','더','좀','안','못','잘','딱','꼭','막','뭐','또','내','나의','이게','제가','내가','너','넌','왜','다','아','어머','1년','10년','20년','30년','자','특히나','만약에','근데','그냥','아니면','별로','The','that','cannot','shed','its','last','but','not','Number'}
DEP={'때','게','거','것','수','건','적','줄','뿐','데'}
def split(g):
    L=lambda ws: len(' '.join(x['w'] for x in ws))
    if len(g)<=4 and L(g)<=20: return [g]
    n=len(g); k=max(2,-(-n//4))
    while True:
        best=None
        # 고르게 k조각, 끊는 자리는 쉼표·어미 우선
        import itertools
        size=n/k; cuts=[]
        prev=0
        for j in range(1,k):
            ideal=round(j*size); cand=[c for c in range(max(prev+1,ideal-1),min(n-1,ideal+1)+1)]
            def score(c):
                t=g[c-1]['w']; s=abs(c-j*size)
                if t.endswith(','): s-=1.2
                elif re.sub(r'\W','',t)[-1:] in END: s-=0.6
                if re.sub(r'\W','',t) in NOB: s+=2.0
                nx=re.sub(r'[^\w]','',g[c]['w'])
                if nx in DEP or any(nx.startswith(d) and len(nx)<=len(d)+2 for d in ('거','것','때','수','게','경우','같은','적','줄','뿐')): s+=2.5
                s-= min(0.3,(g[c]['s']-g[c-1]['e']))*3
                return s
            c=min(cand,key=score); cuts.append(c); prev=c
        parts=[g[x:y] for x,y in zip([0]+cuts,cuts+[n])]
        if all(len(p)<=4 and L(p)<=21 for p in parts) or k>=n:
            # 한 어절짜리 조각은 옆에 붙일 수 있으면 붙임
            ch=True
            while ch:
                ch=False
                for i,p in enumerate(parts):
                    if len(p)==1 and len(parts)>1:
                        for j in ([i-1,i+1] if i>0 else [i+1]):
                            if 0<=j<len(parts) and len(parts[j])<=3 and L(parts[j]+p)<=21:
                                parts[min(i,j)]=parts[min(i,j)]+parts[max(i,j)] if j>i else parts[j]+p; del parts[max(i,j)]; ch=True; break
                    if ch: break
            return parts
        k+=1
cues=[]
for g in groups:
    for p in split(g):
        txt=' '.join(x['w'] for x in p)
        txt=re.sub(r'[\.,]$','',txt)
        s0=p[0]['s'] if p[0].get('fa') else snap_on(p[0]['s'])
        e0=p[-1]['e'] if p[-1].get('fa') else snap_off(p[-1]['e'])
        cues.append(dict(t=txt,s=s0,e=e0,ws=p[0]['s'],g=p[0]['g']))
# 쉼 앞뒤 자막은 실제 소리 시작/끝에 딱 맞춤
for c in cues:
    k=int(c['s']*100)
    if k>40 and not voiced[k-40:k-12].any() and voiced[k-12:k+40].any():
        c['s']=(k-12+int(np.argmax(voiced[k-12:k+40])))*0.01
    k=int(c['e']*100)
    if k+40<len(voiced) and not voiced[k+12:k+40].any() and voiced[k-40:k+12].any():
        c['e']=(k+12-int(np.argmax(voiced[k-40:k+12][::-1])))*0.01+0.03
for x,y in zip(cues,cues[1:]):
    if y['s']-x['e']<0.1 or x['e']>y['s']: x['e']=y['s']   # 0.1초 미만 틈만 이어 붙임(깜빡임 방지), 나머지는 말 끝나는 순간 사라짐
# 제목이 떠 있는 동안 말 자막 숨김
ev_cards=[]
for num,title,s in CARDS:
    gs={c['g'] for c in cues if s-0.05<=c['ws']<s+2.0}
    inside=[c for c in cues if c['g'] in gs and c['ws']>=s-0.05]
    e=max([c['e'] for c in inside]+[s+3.0]); e=min(e,s+5.0)
    nxt=[c['s'] for c in cues if c['ws']>=s-0.05 and c not in inside]
    if nxt: e=min(e,nxt[0])
    for c in cues:
        if c in inside or s-0.05<=c['ws']<e-0.1: c['hide']=True
        elif c['s']<s<c['e']: c['e']=s
    ev_cards.append((s,e,num,title))
YEL=['만날 가치가 없습니다','한번 실험을 해보십시오','거리를 천천히 두는 거']
def ts(t):
    t=max(0,t); return f"{int(t//3600)}:{int(t%3600//60):02d}:{t%60:05.2f}"
def esc(t): return t.replace('{','(').replace('}',')')
hdr=f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: B,Pretendard SemiBold,{SZ_B:.1f},&H00FFFFFF,&H00FFFFFF,&H80000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,8,0,0,0,1
Style: BS,Pretendard SemiBold,{SZ_B:.1f},&H26000000,&H26000000,&HFF000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,8,0,0,0,1
Style: N,조선궁서체,34.0,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,8,0,0,0,1
Style: T,조선궁서체,70.0,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,4,0,8,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
ev=[];srt=[];yl=[]
yB=950+DY_B
for c in cues:
    if c.get('hide') or c['e']-c['s']<0.05: continue
    col=''
    if any(y in c['t'] or c['t'] in y and len(c['t'])>5 for y in YEL): col='\\1c&H55DDFF&'; yl.append(c['t'])
    ev.append(f"Dialogue: 0,{ts(c['s'])},{ts(c['e'])},BS,,0,0,0,,{{\\pos(960,{yB+3:.1f})\\blur5}}{esc(c['t'])}")
    ev.append(f"Dialogue: 1,{ts(c['s'])},{ts(c['e'])},B,,0,0,0,,{{\\pos(960,{yB:.1f}){col}}}{esc(c['t'])}")
    srt.append((c['s'],c['e'],c['t']))
for s,e,num,title in ev_cards:
    ev.append(f"Dialogue: 2,{ts(s)},{ts(e)},N,,0,0,0,,{{\\pos(960,872)}}{num}")
    ev.append(f"Dialogue: 2,{ts(s)},{ts(e)},T,,0,0,0,,{{\\pos(960,912)}}{title}")
open(D+'subs/sub.ass','w').write(hdr+'\n'.join(ev)+'\n')
with open(D+'subs/sub.srt','w') as f:
    for i,(s,e,t) in enumerate(srt,1):
        f.write(f"{i}\n0{ts(s).replace('.',',')}0 --> 0{ts(e).replace('.',',')}0\n{t}\n\n")
json.dump([dict(s=round(s,2),e=round(e,2),num=n,title=t) for s,e,n,t in ev_cards],open(D+'subs/cards.json','w'),ensure_ascii=False)
shown=[c for c in cues if not c.get('hide')]
print('cues',len(shown),'yellow',yl)
print('max words',max(len(c['t'].split()) for c in shown),'max chars',max(len(c['t']) for c in shown))
print('1어절:',sum(len(c['t'].split())==1 for c in shown),'| short<0.4s:',[c['t'] for c in shown if c['e']-c['s']<0.4][:15])
for s,e,n,t in ev_cards: print(n,round(s,2),round(e,2),t)
