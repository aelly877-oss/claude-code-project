import json,subprocess,os
G=[ # name, file, [attempts as (segidx list or (s,e)), kept marker]
('01_인트로첫문장','C_174343',[[0],[1]]),
('02_첫번째제목','C_174343',[[2],[3]]),
('03_에너지드레이너','C_174343',[[8],[9]]),
('04_들어주기만','C_174343',[[32],[33],[34]]),
('05_내얘기할수없는','C_174343',[[37],[38]]),
('06_무료상담사앞','C_174343',[[48],[49],[50,51,52]]),
('07_드레인된다','C_174343',[[53,54],[55,56],[57],[58]]),
('08_에너지설명v1v2','C_174343',[[61,62,63,64],[82,83,84,85]]),
('09_에너지있을때','C_174343',[[89],[90],[91]]),
('10_두번째제목','C_174343',[[111],[112],[113]]),
('11_친해진케이스','C_174343',[[117],[118]]),
('12_만날가치없다','C_174343',[[123],[124]]),
('13_죄책감','B_174238',[[5,6],[7]]),
('14_더나은사람','B_174238',[[30],[31]]),
('15_넘버쓰리','B_174238',[[52,53],[54,55]]),
('16_운이좋아서','B_174238',[[80],[81]]),
('17_세네카','B_174238',[(86.0,91.6),(91.6,97.9),(97.9,105.5)]),
('18_넘버파이브','A_174009',[(260.1,263.8),(264.2,266.5),(266.5,268.6)]),
('19_니체','A_174009',[(328.9,331.7),(338.7,344.0),(345.9,349.0)]),
('20_댓글부탁','A_174009',[[139,140,141],[142,143]]),
]
plan=json.load(open('plan.json'))
for name,f,atts in G:
    segs=json.load(open(f'tr/{f}.json'))
    rows=[]
    for k,a in enumerate(atts):
        s,e=(segs[a[0]]['start'],segs[a[-1]]['end']) if isinstance(a,list) else a
        mid=(s+e)/2
        kept=any(x<=mid<=y for x,y in plan[f])
        ts=[s+(e-s)*q for q in (0.1,0.37,0.63,0.9)]
        imgs=[]
        for j,t in enumerate(ts):
            o=f'look/_{name}_{k}_{j}.jpg'
            lab=f"try{k+1} {'KEPT' if kept else 'cut'} t={t:.1f}s"
            subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ss',f'{t:.2f}','-i',f'src/{f}.mp4','-frames:v','1','-vf',
              f"transpose=1,crop=1080:900:420:0,scale=300:-1,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf:text='{lab}':x=4:y=4:fontsize=14:fontcolor=yellow:box=1:boxcolor=black",o],check=True)
            imgs.append(o)
        rows.append(imgs)
    args=[];[args.extend(['-i',x]) for r in rows for x in r]
    n=len(rows)
    layout='|'.join(f'{c*300}_{r*250}' for r in range(n) for c in range(4))
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y',*args,'-filter_complex',f'xstack=inputs={4*n}:layout={layout}:fill=black',f'look/{name}.jpg'],check=True)
    for r in rows:
        for x in r: os.remove(x)
print('ok')
