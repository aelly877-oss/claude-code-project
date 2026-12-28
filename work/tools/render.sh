set -e
cd /home/user/work
for x in C_174343 B_174238 A_174009; do
  ffmpeg -v error -y -i src/$x.mp4 -an -vf "select='$(cat out/$x.sel)',setpts=N/30/TB,transpose=1,format=yuv420p" -r 30 -c:v libx264 -preset veryfast -crf 21 -maxrate 6M -bufsize 12M -threads 4 out/$x.v.mp4
  echo "VDONE $x"
done
printf "file '%s'\n" C_174343.v.mp4 B_174238.v.mp4 A_174009.v.mp4 > out/vlist.txt
ffmpeg -v error -y -f concat -safe 0 -i out/vlist.txt -c copy out/all.v.mp4
ffmpeg -v error -y -i out/all.cut.wav -af "volume=6.4dB,alimiter=limit=0.891:attack=5:release=50:level=false" -ar 48000 out/all.norm.wav
ffmpeg -v error -y -i out/all.v.mp4 -i out/all.norm.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -shortest -movflags +faststart out/final.mp4
echo ALLDONE
