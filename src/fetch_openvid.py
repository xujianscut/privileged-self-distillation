"""Pick N OpenVid clips (>=8.5 s, landscape) from part0.zip via HTTP range reads; write mp4 + manifest."""
import csv, json, os, sys, random
from remotezip import RemoteZip
OUT = sys.argv[1]; N = int(sys.argv[2]); CSV = sys.argv[3]
os.makedirs(OUT, exist_ok=True)
url = "https://huggingface.co/datasets/nkp37/OpenVid-1M/resolve/main/OpenVid_part0.zip"
with RemoteZip(url) as z:
    names = {os.path.basename(n): n for n in z.namelist() if n.endswith('.mp4')}
    print('part0 mp4:', len(names), flush=True)
    rows = []
    with open(CSV, newline='') as f:
        for r in csv.DictReader(f):
            if r['video'] in names:
                rows.append(r)
    print('csv matched:', len(rows), 'cols', list(rows[0].keys()), flush=True)
    def ok(r):
        try:
            return float(r['seconds']) >= 8.5 and float(r['fps']) >= 23 and float(r.get('motion score', r.get('motion', 0)) or 0) > 1.0
        except Exception:
            return False
    cand = [r for r in rows if ok(r) and not r['video'].startswith('celebv')]
    print('eligible:', len(cand), flush=True)
    random.Random(0).shuffle(cand)
    man = []
    for r in cand[:N]:
        z.extract(names[r['video']], OUT)
        man.append(dict(video=os.path.join(OUT, names[r['video']]), prompt=r['caption'], seconds=r['seconds'], fps=r['fps']))
        print('got', r['video'], r['seconds'], flush=True)
json.dump(man, open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
