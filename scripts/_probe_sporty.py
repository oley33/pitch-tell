import re
import sys

with open(sys.argv[1], encoding="utf-8", errors="ignore") as f:
    html = f.read()

print(f"size: {len(html)}")
mp4s = re.findall(r"https?://[^\s\"'<>]+\.mp4[^\s\"'<>]*", html)
print(f"mp4 urls found: {len(mp4s)}")
for u in mp4s[:6]:
    print(" ", u)
vid_src = re.findall(r"<video[^>]*src=[\"']([^\"']+)", html)
print("video tag srcs:", vid_src[:3])
src_tag = re.findall(r"<source[^>]*src=[\"']([^\"']+)", html)
print("source tag srcs:", src_tag[:3])
data_url = re.findall(r"data-url=[\"']([^\"']+)", html)
print("data-url attrs:", data_url[:3])
