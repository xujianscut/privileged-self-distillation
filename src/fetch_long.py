"""Collect N long OpenVid clips (>=MINSEC s, fps>=23, motion>1, not celebv/magictime) across part zips via HTTP range reads."""
import csv, json, os, sys, random
from remotezip import RemoteZip
OUT, N, CSV, MINSEC = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
PARTS = [int(x) for x in sys.argv[5].split(',')]
PER_PART = int(sys.argv[6]) if len(sys.argv) > 6 else 40
os.makedirs(OUT, exist_ok=True)
rows = {}
with open(CSV, newline='') as f:
    for r in csv.DictReader(f):
        try:
            if float(r['seconds']) >= MINSEC and float(r['fps']) >= 23 and float(r['motion score'] or 0) > 1.0 \
               and not r['video'].startswith(('celebv', 'magictime')):
                rows[r['video']] = r
        except Exception:
            pass
print('csv eligible', len(rows), flush=True)
manp = os.path.join(OUT, 'manifest.json')
man = json.load(open(manp)) if os.path.exists(manp) else []
have = {os.path.basename(m['video']) for m in man}
for p in PARTS:
    if len(man) >= N: break
    url = f"https://huggingface.co/datasets/nkp37/OpenVid-1M/resolve/main/OpenVid_part{p}.zip"
    try:
        with RemoteZip(url) as z:
            names = {os.path.basename(n): n for n in z.namelist() if n.endswith('.mp4')}
            cand = sorted(k for k in names if k in rows and k not in have)
            random.Random(p).shuffle(cand)
            print(f'part{p}: mp4 {len(names)} eligible {len(cand)}', flush=True)
            for k in cand[:PER_PART]:
                if len(man) >= N: break
                z.extract(names[k], OUT)
                r = rows[k]
                man.append(dict(video=os.path.join(OUT, names[k]), prompt=r['caption'], seconds=r['seconds'], fps=r['fps'], part=p))
                have.add(k)
            json.dump(man, open(manp, 'w'), indent=1)
            print('total', len(man), flush=True)
    except Exception as e:
        print('part', p, 'error', repr(e), flush=True)
print('DONE', len(man))
