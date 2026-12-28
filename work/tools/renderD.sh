set -e
cd /home/user/work
ffmpeg -nostdin -v error -y -i src/D_first.mp4 -vn -af "aselect='$(cat out/D_first.sel)',asetpts=N/SR/TB" -ar 48000 -ac 2 out/D_first.cut.wav
ffmpeg -nostdin -v error -y -i src/D_first.mp4 -an -vf "select='$(cat out/D_first.sel)',setpts=N/30/TB,transpose=2,format=yuv420p" -r 30 -c:v libx264 -preset veryfast -crf 21 -maxrate 6M -bufsize 12M -threads 4 out/D_first.v.mp4
echo VDONE
ffmpeg -nostdin -hide_banner -i out/D_first.cut.wav -af ebur128 -f null - 2>&1 | grep -E "^\s+I:" | tail -1
