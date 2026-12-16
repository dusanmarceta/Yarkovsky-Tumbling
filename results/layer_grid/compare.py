'''Table of the validation runs: drift relative to the uniform-grid baseline (code before the geometric grid).'''
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from validate import parse

def nodes(label, name):
    log = f'{HERE}/log/{label}_{name}.log'
    if os.path.exists(log):
        m = re.search(r'Geometric layer grid: (\d+) nodes', open(log).read())
        if m:
            return int(m.group(1))
    cfg = f'{HERE}/cfg/{label}_{name}.yaml'
    if os.path.exists(cfg):
        m = re.search(r'^n_layers:\s*(\d+)', open(cfg).read(), re.M)
        return int(m.group(1)) if m else None
    return None

rows = []
for f in sorted(os.listdir(f'{HERE}/out')):
    m = re.match(r'(baseline|new)_(.+)\.txt$', f)
    if not m or f.endswith('_p.txt'):
        continue
    label, name = m.groups()
    r = parse(f'{HERE}/out/{f}')
    if r:
        rows.append((name.partition('@')[0], name, label, r))
print(f"{'run':22s} {'nodes':>6s} {'drift [m/s]':>15s} {'vs baseline':>12s} {'orbits':>6s} {'time [s]':>8s}")
for case in sorted({c for c, *_ in rows}):
    base = next((r for c, n, l, r in rows if c == case and n == case and l == 'baseline'), None)
    for c, n, l, r in sorted([x for x in rows if x[0] == case], key=lambda x: (x[2] != 'baseline', x[1])):
        d = float(r['drift (m/s)'])
        rel = f"{(d / float(base['drift (m/s)']) - 1) * 100:+.4f}%" if base else ''
        print(f"{l + '_' + n:22s} {str(nodes(l, n)):>6s} {d:15.8e} {rel:>12s} {r.get('orbits', ''):>6s} {r.get('wall time (s)', ''):>8s}")
