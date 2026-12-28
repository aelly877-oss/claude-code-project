# 한국어 wav2vec2 CTC 강제 정렬로 단어 시작/끝을 다시 잼 (20ms 단위)
import json,re,numpy as np
P='/root/.cache/huggingface/hub/models--kresnik--wav2vec2-large-xlsr-korean/snapshots/629c9a3501c10ba128bf3fa1eebb12af3be03f61'
V=json.load(open(P+'/vocab.json')); BL=V['[PAD]']; BAR=V['|']
FR=0.02
DIG={'1':'일','2':'이','3':'삼','4':'사','5':'오','10':'십','20':'이십','30':'삼십'}
def toks(word):
    w=re.sub(r'[^\w]','',word)
    m=re.match(r'^(\d+)(.*)$',w)
    if m and m[1] in DIG: w=DIG[m[1]]+m[2]
    out=[]
    for c in w:
        if c in V and '가'<=c<='힣': out.append(V[c])
        elif '가'<=c<='힣': out.append(-1)
    if not out: out=[-1]                      # 영어·숫자 → 아무 글자(별표)
    # 영어 단어는 길이에 비례해 별표 몇 개
    if re.match(r'^[A-Za-z]+$',w): out=[-1]*max(1,len(w)//3)
    m2=re.match(r'^([A-Za-z]+)(.+)$',w)
    if m2: out=[-1]*max(1,len(m2[1])//3)+[V.get(c,-1) for c in m2[2]]
    return out
def align(E,toklist):
    N=E.shape[0]
    blank=np.logaddexp(E[:,BL],E[:,BAR])
    nb=E.copy(); nb[:,BL]=-1e9; nb[:,BAR]=-1e9; star=nb.max(1)-1.0
    L=len(toklist); S=2*L+1
    em=np.empty((N,S),np.float32)
    em[:,0::2]=blank[:,None]
    for i,t in enumerate(toklist): em[:,2*i+1]=star if t<0 else E[:,t]
    can2=np.zeros(S,bool)
    for i in range(1,L): can2[2*i+1]= toklist[i]<0 or toklist[i]!=toklist[i-1]
    D=np.full((N,S),-1e18); B=np.zeros((N,S),np.int8)
    D[0,0]=em[0,0]; D[0,1]=em[0,1]
    for n in range(1,N):
        p=D[n-1]; c0=p; c1=np.r_[-1e18,p[:-1]]; c2=np.where(can2,np.r_[-1e18,-1e18,p[:-2]],-1e18)
        st=np.stack([c0,c1,c2]); k=st.argmax(0); D[n]=st[k,np.arange(S)]+em[n]; B[n]=k
    s=S-1 if D[-1,S-1]>=D[-1,S-2] else S-2
    path=np.zeros(N,int)
    for n in range(N-1,-1,-1):
        path[n]=s; s-=int(B[n,s])
    return path
def refine(W,E,voiced):
    groups={}
    for i,w in enumerate(W): groups.setdefault(w['g'],[]).append(i)
    order=sorted(groups.values(),key=lambda ix:W[ix[0]]['s'])
    n_ok=0
    for gi,ix in enumerate(order):
        lo=W[ix[0]]['s']-0.4; hi=W[ix[-1]]['e']+0.4
        if gi>0: lo=max(lo,(W[order[gi-1][-1]]['e']+W[ix[0]]['s'])/2)
        if gi+1<len(order): hi=min(hi,(W[ix[-1]]['e']+W[order[gi+1][0]]['s'])/2)
        a,b=max(0,int(lo/FR)),min(E.shape[0],int(hi/FR)+1); lo=a*FR
        tl=[];own=[]
        for k,i in enumerate(ix):
            t=toks(W[i]['w']); tl+=t; own+=[k]*len(t)
        if b-a < 2*len(tl)+2: continue
        path=align(E[a:b],tl)
        first={};last={}
        for n,s in enumerate(path):
            if s%2==1:
                k=own[(s-1)//2]; first.setdefault(k,n); last[k]=n
        if len(first)<len(ix): continue
        n_ok+=1
        starts=[(a+first[k])*FR for k in range(len(ix))]
        for k,i in enumerate(ix):
            s0=starts[k]; e0=(a+last[k]+1)*FR
            lim=starts[k+1] if k+1<len(ix) else hi
            # 끝: 마지막 글자 뒤로 소리가 이어지는 동안 늘림(다음 단어 시작 전까지)
            f=int(e0/0.01)
            while f<len(voiced) and voiced[f] and (f+1)*0.01<lim: f+=1
            W[i]['e2']=max(e0,f*0.01)
            # 시작: 첫 글자 직전 소리가 시작되는 곳까지 당김(앞 단어 마지막 글자 뒤, 최대 0.15초)
            prev=(a+last[k-1]+1)*FR if k>0 else lo
            g=int(s0/0.01); lim0=max(prev,s0-0.15)
            while g>0 and voiced[g-1] and (g-1)*0.01>=lim0: g-=1
            W[i]['s2']=g*0.01
    return n_ok,len(order)
