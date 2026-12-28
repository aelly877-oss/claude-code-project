import subprocess,sys
H="""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: D,조선궁서체,70,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,8,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
def ev(lines):
    return H+''.join(f"Dialogue: {l},0:00:00.00,0:00:05.00,D,,0,0,0,,{t}\n" for l,t in lines)
def title(num,txt,variant):
    L=[]
    if variant=='old':
        return [(1,r"{\pos(960,872)\fs34\bord2\3c&H000000&}"+num),(1,r"{\pos(960,912)\fs70\bord4\3c&H000000&}"+txt)]
    if variant=='A': # no outline, soft shadow
        for y,fs,t in [(872,34,num),(912,70,txt)]:
            L.append((0,rf"{{\pos(960,{y+3})\fs{fs}\bord0\blur10\1c&H000000&\1a&H40&}}"+t))
            L.append((1,rf"{{\pos(960,{y})\fs{fs}\bord0}}"+t))
    if variant=='B': # hairline outline + soft shadow
        for y,fs,t in [(872,34,num),(912,70,txt)]:
            L.append((0,rf"{{\pos(960,{y+3})\fs{fs}\bord0\blur10\1c&H000000&\1a&H40&}}"+t))
            L.append((1,rf"{{\pos(960,{y})\fs{fs}\bord1\3c&H000000&\3a&H80&}}"+t))
    return L
def render(lines,base,out):
    open('t.ass','w').write(ev(lines))
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',base,'-vf','subtitles=t.ass','-frames:v','1',out],check=True)
for v in ['old','A','B']:
    render(title('01','만나고 오면 기가 빠지는 사람',v),'base.png',f't_{v}.png')
# emphasis big gungseo (2.3x of 56 = ~130)
def emph(txt,fs):
    return [(0,rf"{{\pos(960,{1000-fs+6})\fs{fs}\bord0\blur12\1c&H000000&\1a&H30&}}"+txt),(1,rf"{{\pos(960,{1000-fs})\fs{fs}\bord1\3c&H000000&\3a&H80&}}"+txt)]
render(emph('잘 못 씁니다',130),'base2.png','e_130.png')
render(emph('잘 못 씁니다',160),'base2.png','e_160.png')
for fn,nm in [('Playfair Display','pf'),('Cormorant Garamond Light','cg')]:
    t=r"I never bring home the character I took out with me."
    fs=64 if nm=='pf' else 74
    render([(0,rf"{{\pos(960,{956})\fn{fn}\i1\fs{fs}\bord0\blur10\1c&H000000&\1a&H40&}}"+t),(1,rf"{{\pos(960,{953})\fn{fn}\i1\fs{fs}\bord1\3c&H000000&\3a&H80&}}"+t)],'base2.png',f'en_{nm}.png')
