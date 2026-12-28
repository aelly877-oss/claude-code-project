import torch,numpy as np,wave
from transformers import Wav2Vec2ForCTC
P='/root/.cache/huggingface/hub/models--kresnik--wav2vec2-large-xlsr-korean/snapshots/629c9a3501c10ba128bf3fa1eebb12af3be03f61'
torch.set_num_threads(8)
m=Wav2Vec2ForCTC.from_pretrained(P).eval()
w=wave.open('new16.wav');a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
a=(a-a.mean())/(a.std()+1e-7)
SR=16000;C=30*SR;O=2*SR;out=[]
pos=0
while pos<len(a):
    s=max(0,pos-O); e=min(len(a),pos+C+O)
    with torch.no_grad(): lg=m(torch.from_numpy(a[s:e])[None]).logits[0].log_softmax(-1).numpy()
    fr=lambda t:int(round(t/320))
    out.append(lg[fr(pos-s):fr(pos-s)+fr(min(C,len(a)-pos))])
    pos+=C; print(pos/SR,flush=True)
E=np.concatenate(out); np.save('subs/emis.npy',E.astype(np.float32)); print(E.shape, len(a)/SR/E.shape[0])
