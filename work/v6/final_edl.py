import json
segs=json.load(open('segs.json')); fix=json.load(open('fix.json'))
OK_END={12.84,19.07,40.8,46.03,46.97,60.05,75.23,85.12,87.23,96.96,114.82,134.4,146.31,154.0,157.41,177.31,183.03,184.28,187.58,208.91,220.97,222.81,227.53,229.61,257.31,300.51,306.22,317.8,325.9,330.3,344.42,354.62,379.87,383.8,391.13,413.11,425.73,430.7,443.7,484.5,529.08,534.95,545.62,549.3,576.47,590.8,597.17}
OK_START={5.27,12.84,13.61,15.73,24.3,53.7,55.77,58.8,75.23,95.81,98.2,134.4,146.31,149.03,157.41,167.19,177.31,219.69,220.97,227.53,262.19,283.0,302.52,305.27,306.22,316.56,333.43,336.31,371.74,395.07,492.7,503.88,508.23,522.29,551.96,554.3,559.44,576.47,581.3}
CAP_E,CAP_S=0.35,0.30
edl=[dict(src=s['n'],ss=s['ss'],se=s['se'],es=s['es'],ee=s['ee']) for s in segs]
log=[]
for f in fix:
    i=f['i']; t=round(f['t'],2)
    if f['add_end'] and t in OK_END:
        d=min(f['add_end'],CAP_E); edl[i]['se']+=d; log.append((t,'말끝',round(d,2)))
    if f['add_start'] and t in OK_START:
        d=min(f['add_start'],CAP_S); edl[i+1]['ss']-=d; log.append((t,'첫소리',round(d,2)))
# 9:29 "이게 그리고 여러분" 첫소리
for e in edl:
    if abs(e['es']-569.49)<0.05: e['ss']=514.70; log.append((569.49,'첫소리(이게)',0.24))
# 사용자가 가공한 이야기 구간은 편집본 그대로
for e in edl:
    if abs(e['es']-288.88)<0.05: e.update(src='HER',ss=e['es'],se=e['ee'])
# 마지막: '알겠죠' 직전까지
edl[-1]['se']=579.80
json.dump(edl,open('edl_final.json','w'),indent=0)
print(len(edl),'fixes',len(log))
for x in log: print(f"{int(x[0]//60)}:{x[0]%60:05.2f} {x[1]} +{x[2]}s")
print('total src dur',round(sum(e['se']-e['ss'] for e in edl),2))
