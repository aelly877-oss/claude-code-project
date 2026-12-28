import json,numpy as np,wave
def rd(p):
    w=wave.open(p); return np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
A=rd('../v6/new16.wav'); N=rd('a16.wav')
segs=json.load(open('map_edl.json'))
W=4000
for s in segs:
    if s['rel']<=0.05: continue
    print('SEG',round(s['ns'],2),round(s['ne'],2),'off',round(s['off'],3))
    for a in range(int(s['ns']*16000),int(s['ne']*16000)-W+1,W//2):
        b=N[a:a+W]; en=np.sqrt((b**2).mean())
        o=int(round(s['off']*16000)); r=((b-A[a+o:a+o+W])**2).mean()/((b**2).mean()+1e-9)
        # search best offset within +-3s
        lo=a+o-48000; seg=A[max(0,lo):a+o+48000+W]
        L=1<<int(np.ceil(np.log2(len(seg)+W)))
        c=np.fft.irfft(np.fft.rfft(seg,L)*np.conj(np.fft.rfft(b,L)),L)[:len(seg)-W+1]
        e=np.sqrt(np.convolve(seg**2,np.ones(W),'valid'))*np.sqrt((b**2).sum())+1e-9
        k=int(np.argmax(c/e)); bo=(max(0,lo)+k-a)/16000
        print(f"  {a/16000:7.2f} en{en:.3f} rel{r:.2f} best_off{bo:.3f} nc{(c/e)[k]:.2f}")
