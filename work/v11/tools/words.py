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
json.dump(W,open('/home/user/work/v11/words_v6b.json','w'),ensure_ascii=False)
print('words',len(W))
