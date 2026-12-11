#!/usr/bin/env bash
# Local video for the ground-truth editor: 480p picture + the very .opus file the evaluation reads,
# so a boundary placed on this video is a boundary in the evaluated audio. Stays in data/ (git-ignored).
# Usage: scripts/fetch_vod_video.sh [video_id ...]   (default: every VOD under data/demo_vods)
set -u
cd "$(dirname "$0")/.."
D=data/demo_vods
[ $# -gt 0 ] || set -- $(cd $D && ls *.opus | sed 's/\.opus$//')
for v in "$@"; do
  [ -s "$D/$v.mp4" ] && continue
  uvx --from 'yt-dlp[default]' yt-dlp --js-runtimes node --no-progress --no-warnings -N 4 \
    -f '397/135/134/bv*[height<=480][ext=mp4]' -o "$D/$v.picture.mp4" -- "https://www.youtube.com/watch?v=$v" >/dev/null \
  && ffmpeg -v error -y -i "$D/$v.picture.mp4" -i "$D/$v.opus" -map 0:v -map 1:a -c copy -movflags +faststart -f mp4 "$D/$v.mp4.part" \
  && mv "$D/$v.mp4.part" "$D/$v.mp4" && rm "$D/$v.picture.mp4" \
  && echo "ok $v $(du -h "$D/$v.mp4" | cut -f1) $(date +%T)" || echo "FAILED $v"
done
