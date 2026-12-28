# 영상 01 v11 자막 — §11-1 사양 + §17 센스 규칙 + AELLY 12/21 지시
import json,re,wave,numpy as np,sys
D='/home/user/work/v11/'
CFG=dict(title_bord=1, emph_scale=2.3, en_font='Montserrat Thin SemiBold', en_it=0, en_b=0)
for a in sys.argv[1:]:
    k,v=a.split('='); CFG[k]=type(CFG[k])(v) if not isinstance(CFG[k],str) else v
SZ_B=66.8; DY_B=-9; FB='Pretendard SemiBold'; FG='조선궁서체'; FE=CFG['en_font']
W=json.load(open(D+'words_new.json'))
for w in W: w['w']=w['w'].strip()
# ── 빠진 말 넣기 (소리로 확인)
W+=[dict(w='기뻐하지',s=213.62,e=214.17,g=80),dict(w='OK,',s=208.88,e=209.16,g='ok3')]
for w in W:
    if 209.3<w['s']<209.5 and w['w'].startswith('자'): w['g']='ok3'
W.sort(key=lambda w:w['s'])
# ── 표기 고치기 (AELLY 지시)
def rep(t0,t1,old,new):
    for w in W:
        if t0<=w['s']<=t1 and re.sub(r'[\.\,\?\!]','',w['w'])==old:
            tail=re.findall(r'[\.\,\?\!]+$',w['w']); w['w']=new+(tail[0] if tail and not new.endswith(('?','.')) else ''); return
    raise SystemExit(f'not found {old} {t0}')
def join(t0,t1,a,b,new):
    for i in range(len(W)-1):
        if t0<=W[i]['s']<=t1 and re.sub(r'\W','',W[i]['w'])==a and re.sub(r'\W','',W[i+1]['w'])==b:
            W[i]['w']=new; W[i]['e']=W[i+1]['e']; del W[i+1]; return
    raise SystemExit(f'not found {a} {b}')
join(186,190,'세이브를','해야지','구해야지')          # 3:07
rep(120,126,'퍼스널리티','Personality(성격)')        # 2:04
rep(359,363,'컬처가','문화가')                       # 6:00
rep(209,212,'중요하죠','중요하죠?')                  # 3:30
rep(446,448,'있어','있어?')                         # 7:27 왜 거기 있어?
for w in W:
    if re.sub(r'\W','',w['w'])=='오케이': w['w']='OK?'
    if w['w'] in ('2.','3','4','5,'): w['w']=w['w'].rstrip('.,')
# ── 소리 (새 영상)
wf=wave.open(D+'a16.wav'); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
db=20*np.log10(np.sqrt((a[:len(a)//160*160].reshape(-1,160)**2).mean(1))+1e-9)
voiced=db>np.percentile(db,20)+12
def on_at(t):   # t 근처 실제 소리 시작
    k=int(t*100); seg=voiced[max(0,k-8):k+20]; i=np.where(seg)[0]
    return (max(0,k-8)+i[0])*0.01 if len(i) else t
def off_at(t):  # t 근처 실제 소리 끝
    k=int(t*100); lo=max(0,k-20); seg=voiced[lo:k+25]; i=np.where(seg)[0]
    if not len(i): return t
    j=lo+i[-1]
    # 소리가 이어지면(다음 말) 그 자리, 아니면 끝난 순간
    return (j+1)*0.01
# ── 문장 끝 판단 (§17)
SENT=re.compile(r'(습니다|니다|어요|에요|예요|아요|세요|십시오|해요|거든요|잖아요|네요|군요|죠|요|다|까|야|어|지|해)[\.\?\!]?$')
def ends_sentence(i):
    t=W[i]['w']
    if re.search(r'[\.\?\!]$',t): return True
    nx=W[i+1] if i+1<len(W) else None
    gap=(nx['s']-W[i]['e']) if nx else 9
    core=re.sub(r'\W','',t)
    if len(core)<=1: return False
    if re.search(r'(습니다|니다|어요|에요|예요|아요|세요|십시오|거든요|잖아요|네요|죠)$',core): return True
    if re.search(r'(요|다)$',core) and gap>0.15: return True
    if re.search(r'(거야|빨려|있어|했어|없어|해)$',core) and gap>0.2: return True
    return False
# ── 강조 (AELLY 지정)  (대략 시간, 강조할 말)
EMPH=[(108,'똑같은 사람들'),(70,'잘 못 씁니다'),(86,'없애버리는 거랑 똑같거든요?'),(192,'초를 친다'),
      (250,'꼭 있어요'),(255,'깎아서 내리치죠'),(296,'어머, 몰랐어'),(448,'안 건강할 수 있습니다'),(570,'어느 정도의 관심을 주는 거거든요')]
FORCE=[(35,'내'),(478.5,'왜냐하면'),(483.5,'만약에'),(322,'부정적인'),(446,'이거를'),(447.5,'굉장히'),(569,'사실은')]   # 여기서 새 자막 시작
def find_phrase(t,ph):
    ws=ph.split()
    best=None
    for i in range(len(W)-len(ws)+1):
        if all(re.sub(r'\W','',W[i+j]['w'])==re.sub(r'\W','',x) for j,x in enumerate(ws)):
            d=abs(W[i]['s']-t)
            if best is None or d<best[0]: best=(d,i)
    if best is None or best[0]>15: raise SystemExit('emph not found '+ph)
    return best[1],best[1]+len(ws)
brk_before=set(); emph_rng=[]
for t,ph in EMPH:
    i,j=find_phrase(t,ph); brk_before|={i,j}; emph_rng.append((i,j))
for t,wd in FORCE:
    i,_=find_phrase(t,wd); brk_before.add(i)
# 7:27 '굉장히'는 앞 문장 쪽에 남기고 강조는 '안 건강할 수 있습니다'
# ── 항목 제목: 번호(말한 그대로) → 제목(말할 때)
CARDS=[('첫 번째',4.6,'만나고 오면 기가 빠지는 사람',5.25,7.6),('Number 2',97.3,'성장이 멈춘 사람',98.05,99.0),
       ('Number 3',209.7,'잘되는 걸 기뻐하지 못하는 사람',212.5,214.6),('Number 4',351.1,'세상의 룰에서 벗어나지 않는 사람',352.1,355.8),
       ('Number 5',464.7,'항상 자기가 옳다고 생각하는 사람',466.55,467.9)]
# 번호를 말한 단어들 / 제목을 말한 단어들은 말 자막에서 빼고 카드로 보여줌
def idx_at(t): return min(range(len(W)),key=lambda i:abs(W[i]['s']-t))
card_words=set(); card_ev=[]
for lab,ls,title,ts_,te_t in CARDS:
    i=idx_at(ls); j=idx_at(ts_)
    nl=2 if lab!='첫 번째' else 2
    lab_w=list(range(i,i+nl))
    # 제목 문장: 제목 시작부터 문장 끝까지
    k=max(x for x in range(len(W)) if W[x]['s']<=te_t)
    title_w=list(range(j,k+1))
    card_words|=set(lab_w)|set(title_w)
    brk_before|={i,i+nl,j,k+1}
    card_ev.append(dict(lab=lab,title=title,ls=on_at(W[i]['s']),ts=on_at(W[j]['s']),te_word=W[k]['e'],next_i=k+1))
# Number 5 뒤 last but not least 는 따로
i,j=find_phrase(465.2,'last but not least'); brk_before|={i,j}
# ── 대화 연기 (4:41~): 내 대사 / 친구 대사
ME=[(280.9,290.7)]; FRIEND=[(296.3,300.26)]
def who(t):
    if any(a<=t<b for a,b in ME): return 'me'
    if any(a<=t<b for a,b in FRIEND): return 'fr'
    return None
for a_,b_ in ME+FRIEND:
    brk_before.add(idx_at(a_+0.05)); brk_before.add(idx_at(b_))
# ── 묶기
groups=[];g=[]
for i,w in enumerate(W):
    if i in card_words:
        if g: groups.append(g); g=[]
        continue
    if g and (i in brk_before or who(w['s'])!=who(W[g[-1]]['s'])): groups.append(g); g=[]
    g.append(i)
    nx=i+1
    if nx>=len(W) or W[nx]['s']-w['e']>0.3 or ends_sentence(i) or W[nx].get('g')!=w.get('g') and W[nx]['s']-w['e']>0.12:
        groups.append(g); g=[]
if g: groups.append(g)
NOB={'다른','좋은','큰','많은','새로운','어느','모든','할','수','그렇게','어떤','다섯','한','두','세','네','이','그','저','이런','그런','너무','정말','굉장히','가장','더','좀','안','못','잘','딱','꼭','막','뭐','또','내','나의','이게','제가','내가','너','넌','왜','아','어머','1년','10년','20년','30년','자','특히나','만약에','근데','그냥','아니면','별로','The','that','cannot','shed','its','이','이렇게','거의','갑자기','계속','항상','본인이','나한테','다른','옛날','최대한으로','어떻게든','제'}
DEP=('거','것','때','수','게','경우','같','적','줄','뿐','데','건','간에','해요','싶')
def L(ix): return len(' '.join(W[x]['w'] for x in ix))
def split(ix):
    n=len(ix)
    if (n<=4 and L(ix)<=21) or n<=1: return [ix]
    best=None
    for c in range(1,n):
        t=re.sub(r'\W','',W[ix[c-1]]['w']); nx=re.sub(r'\W','',W[ix[c]]['w'])
        s=abs(L(ix[:c])-L(ix[c:]))*0.08
        if W[ix[c-1]]['w'].endswith(','): s-=1.5
        if re.search(r'(고|면|서|는데|지만|든|게|도|요|다|며|니까|해서|면서|때)$',t): s-=0.7
        if t in NOB: s+=3
        if nx in DEP or any(nx.startswith(d) and len(nx)<=len(d)+2 for d in DEP): s+=3
        if re.search(r'(은|는|을|를|의|운|한|던|할|된)$',t) and len(t)>=2 and not re.search(r'(는데|으면|하는|이는)$',t): s+=0.4
        if t.endswith('야'): s-=1.5
        if nx.startswith('않'): s+=3
        if re.search(r'(날|볼|갈|울|될)$',t): s+=2.5
        s-=min(0.4,W[ix[c]]['s']-W[ix[c-1]]['e'])*4
        if best is None or s<best[0]: best=(s,c)
    c=best[1]; return split(ix[:c])+split(ix[c:])
def merge1(parts):
    ch=True
    while ch:
        ch=False
        for i,p in enumerate(parts):
            if len(p)==1 and len(parts)>1 and len(re.sub(r'\W','',W[p[0]]['w']))<=3:
                for j in (i-1,i+1):
                    if 0<=j<len(parts) and L(sorted(parts[j]+p))<=22 and len(parts[j])<=3:
                        parts[min(i,j)]=sorted(parts[i]+parts[j]); del parts[max(i,j)]; ch=True; break
            if ch: break
    return parts
cues=[]
emph_set={(i,j) for i,j in emph_rng}
for g in groups:
    is_emph=any(g[0]==i and g[-1]==j-1 for i,j in emph_rng)
    parts=[g] if is_emph else merge1(split(g))
    # 0.3초도 안 되는 조각은 옆 조각에 붙임 (깜빡임 방지)
    ch=True
    while ch and len(parts)>1:
        ch=False
        for i,p in enumerate(parts):
            if W[p[-1]]['e']-W[p[0]]['s']<0.3:
                j=i+1 if i+1<len(parts) else i-1
                if L(sorted(parts[i]+parts[j]))<=24:
                    parts[min(i,j)]=sorted(parts[i]+parts[j]); del parts[max(i,j)]; ch=True; break
    for p in parts:
        txt=' '.join(W[x]['w'] for x in p)
        txt=re.sub(r'[\.,]$','',txt)
        cues.append(dict(t=txt,s=on_at(W[p[0]]['s']),e=off_at(W[p[-1]]['e']),emph=is_emph,who=who(W[p[0]]['s']),i0=p[0],i1=p[-1]))
# 니체 인용: 영어 한 줄, perishes 끝까지
for c in cues:
    if c['t'].startswith('The') and 'snake' not in c['t']:
        pass
q=[c for c in cues if 489<c['s']<492.5 and re.match(r'[A-Za-z]',c['t'])]
if q:
    s0=q[0]['s']; e0=max(c['e'] for c in q)
    for c in q: cues.remove(c)
    nxt=min(c['s'] for c in cues if c['s']>s0)
    cues.append(dict(t='The snake that cannot shed its skin perishes.',s=s0,e=min(nxt,max(e0,off_at(492.2))),emph=False,who=None,quote=True))
cues.sort(key=lambda c:c['s'])
# 다음 말 시작하면 바로 다음 자막 / 0.1초 미만 틈만 이어 붙임
for x,y in zip(cues,cues[1:]):
    if x['e']>y['s'] or y['s']-x['e']<0.1: x['e']=y['s']
    if x['e']-x['s']<0.35: x['e']=min(y['s'],x['s']+0.35)
# ── 카드 시간
cards=[]
for c in card_ev:
    nxt=[q for q in cues if q['s']>=c['ts']]
    nstart=nxt[0]['s'] if nxt else c['te_word']+1
    te=max(off_at(c['te_word'])+0.4, c['ts']+1.8)
    if nstart<te:   # 다음 말 자막을 카드 끝까지 미룸(말은 이미 시작) → 대신 카드는 최소한만
        te=max(nstart, c['ts']+1.8)
        nxt[0]['s']=max(nxt[0]['s'],te)
    else: te=nstart if nstart-te<0.25 else te
    cards.append(dict(c,te=te))
# 번호(라벨)는 번호를 말한 순간부터 제목 끝까지. 라벨과 제목 사이 말 자막은 그대로 보임
# ── 설명 괄호 (6:50~7:08)
NOTE=(410.45,428.0,'(내 선택이 잘못될 수도 있다는 공포심에 이런 얘기를 많이 한다)')
# ── ASS
def ts(t): t=max(0,t); return f"{int(t//3600)}:{int(t%3600//60):02d}:{t%60:05.2f}"
def esc(t): return t.replace('{','(').replace('}',')')
def en(t,base_font,fs=None):
    # 영어 부분만 영어 글씨체로
    fsx=f'\\fs{fs:.1f}' if fs else ''
    return re.sub(r"([A-Za-z][A-Za-z' ]*[A-Za-z]|[A-Za-z])", lambda m: f"{{\\fn{FE}\\b{EB}\\i{EI}\\bord2\\3a&H50&{fsx}}}{m.group(1)}{{\\fn{base_font}\\b0\\i0\\bord1\\3a&H80&\\fs{SZ_B:.1f}}}", t)
EI=CFG['en_it']; EB=CFG['en_b']
EFS=56*CFG['emph_scale']*SZ_B/56
TB=CFG['title_bord']
hdr=f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: B,{FB},{SZ_B:.1f},&H00FFFFFF,&H00FFFFFF,&H80000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,8,0,0,0,1
Style: BS,{FB},{SZ_B:.1f},&H26000000,&H26000000,&HFF000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,8,0,0,0,1
Style: G,{FG},70,&H00FFFFFF,&H00FFFFFF,&H80000000,&H00000000,0,0,0,0,100,100,0,0,1,{TB},0,8,0,0,0,1
Style: GS,{FG},70,&H40000000,&H40000000,&HFF000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,8,0,0,0,1
Style: DK,{FB},10,&H59000000,&H59000000,&HFF000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
ev=[];srt=[]
FRCOL='\\1c&HA0C9E8&'   # 친구 대사: 차분한 베이지 (#E8C9A0)
yB=950+DY_B
def gline(s,e,y,fs,txt,col=''):
    ev.append(f"Dialogue: 3,{ts(s)},{ts(e)},GS,,0,0,0,,{{\\pos(960,{y+3:.1f})\\fs{fs:.1f}\\blur10}}{txt}")
    ev.append(f"Dialogue: 4,{ts(s)},{ts(e)},G,,0,0,0,,{{\\pos(960,{y:.1f})\\fs{fs:.1f}{col}}}{txt}")
for c in cues:
    if c['e']-c['s']<0.05: continue
    t=esc(c['t']); col=FRCOL if c.get('who')=='fr' else ''
    if c.get('who') in ('me','fr') and not c['emph']: t='“'+t+'”'
    if c['emph']:
        n=len(c['t']); fs=min(EFS,1700/(n*0.93))
        if c.get('who')=='fr': t='“'+t+'”'
        gline(c['s'],c['e'],1012-fs,fs,t,col)
    else:
        if c.get('quote'): body=f"{{\\fn{FE}\\b{EB}\\i{EI}\\bord2\\3a&H50&\\fs78}}{t}"
        else: body=en(t,FB,82)
        ev.append(f"Dialogue: 0,{ts(c['s'])},{ts(c['e'])},BS,,0,0,0,,{{\\pos(960,{yB+3:.1f})\\blur5}}{body}")
        ev.append(f"Dialogue: 1,{ts(c['s'])},{ts(c['e'])},B,,0,0,0,,{{\\pos(960,{yB:.1f}){col}}}{body}")
    srt.append((c['s'],c['e'],c['t']))
for c in cards:
    lab=c['lab']
    if lab.startswith('Number'): lt=f"{{\\fn{FE}\\b{EB}\\i{EI}\\bord2\\3a&H50&}}{lab}"
    else: lt=lab
    # 번호: 말한 순간부터 / 제목: 말할 때부터
    gline(c['ls'],c['te'],842,52 if not lab.startswith('Number') else 74,lt)
    gline(c['ts'],c['te'],908,70,c['title'])
    srt.append((c['ts'],c['te'],f"{lab} {c['title']}"))
# 제목이 떠 있을 때 말 자막과 겹치지 않게: 라벨~제목 사이의 말 자막은 라벨 아래(950)에 그대로
# 대화 연기: 화면 살짝 어둡게
for a_,b_ in ME+FRIEND:
    s=min(c['s'] for c in cues if a_<=c['s']<b_); e=max(c['e'] for c in cues if a_<=c['s']<b_)
    ev.append(f"Dialogue: -1,{ts(s)},{ts(e)},DK,,0,0,0,,{{\\pos(0,0)\\p1}}m 0 0 l 1920 0 1920 1080 0 1080{{\\p0}}")
s,e,t=NOTE
ev.append(f"Dialogue: 0,{ts(s)},{ts(e)},BS,,0,0,0,,{{\\pos(960,{878:.1f})\\fs{SZ_B*0.68:.1f}\\blur5}}{t}")
ev.append(f"Dialogue: 1,{ts(s)},{ts(e)},B,,0,0,0,,{{\\pos(960,875)\\fs{SZ_B*0.68:.1f}\\1a&H20&}}{t}")
open(D+'sub.ass','w').write(hdr+'\n'.join(ev)+'\n')
srt.sort()
with open(D+'sub.srt','w') as f:
    for i,(s,e,t) in enumerate(srt,1):
        f.write(f"{i}\n0{ts(s).replace('.',',')}0 --> 0{ts(e).replace('.',',')}0\n{t}\n\n")
json.dump(dict(cues=cues,cards=[{k:v for k,v in c.items()} for c in cards]),open(D+'cues.json','w'),ensure_ascii=False,indent=0)
def mm(t): return f"{int(t//60)}:{t%60:05.2f}"
with open(D+'cues.txt','w') as f:
    for c in cards: f.write(f"CARD {mm(c['ls'])} [{c['lab']}] → {mm(c['ts'])} [{c['title']}] ~ {mm(c['te'])}\n")
    for c in cues: f.write(f"{mm(c['s'])}-{mm(c['e'])} {'★' if c['emph'] else ' '}{c.get('who') or ''} {c['t']}\n")
print('cues',len(cues),'emph',sum(c['emph'] for c in cues),'cards',len(cards))
