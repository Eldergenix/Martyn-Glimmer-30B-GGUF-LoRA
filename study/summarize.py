"""Recalculate descriptive results with Python 3.10+ and no external dependencies."""
import json
from pathlib import Path
from statistics import median
from math import comb

def load(name):
    return json.loads(Path(__file__).with_name(name + '.json').read_text())

def subset(xs, **fields):
    return [x for x in xs if all(x[k] == v for k, v in fields.items())]

def paired(rows, left, right):
    def scores(phase):
        items = subset(rows, phase=phase)
        d = {(x.get('model'), x.get('suite'), x['id']): x['passed'] for x in items}
        assert len(d) == len(items)
        return d
    a, b = scores(left), scores(right)
    assert a.keys() == b.keys() and a
    gained = sum(b[k] and not a[k] for k in a)
    lost = sum(a[k] and not b[k] for k in a)
    n = gained + lost
    p = min(1., 2 * sum(comb(n,i) for i in range(min(gained,lost)+1)) / 2**n)
    print(f'{sum(a.values())}/{len(a)} -> {sum(b.values())}/{len(b)}  gained {gained}, lost {lost}, exact two-sided p={p:g}')

a = load('initial')
print('Seed, full set and subset excluding related tasks')
paired(a, 'base', 'adapter')
paired([x for x in a if x['id'] not in load('weights')['related']], 'base', 'adapter')
for arm in ('base','adapter'):
    print(arm, 'length stops', sum(x['finish']=='length' for x in subset(a,phase=arm)))
print('Combined retention checks')
paired(load('regression'), 'parent', 'release')
for m in ('gguf','pte-mlx'):
    print(m, 'retention, then confirmation')
    paired(subset(load('regression'), model=m),'parent','release')
    paired(subset(load('confirmation'),model=m),'before','after')
for phase in ('before','after'):
    print(phase)
    rows = subset(load('runtime'),phase=phase)
    recall = [x['recall'] for x in rows if x['recall'] is not None]
    print('repairs',sum(x['passed'] for x in rows),len(rows),'by 600 s',sum(x['passed'] and x['ms']<=600000 for x in rows),'recall',sum(recall),len(recall))
    print('elapsed ms, requests, tools',*[sum(x[k] for x in rows) for k in ['ms','requests','tools']])
    r = subset(load('coordination'),version=phase)
    print('scripted overlap, checklist, early recall, reads, median ms', *[sum(x[k] for x in r) for k in ['overlap','finished','recalled','reads']], median(x['ms'] for x in r))
    f = subset(load('followup'),version=phase)
    print('live follow-up hits, count, median ms, calls',sum(x['correct'] for x in f),len(f),median(x['ms'] for x in f),sum(x['calls'] for x in f))
for m in ('gguf','pte'):
    a = subset(load('teams'),model=m)
    print('team baseline',m, sum(x['pass'] for x in a),len(a),sum(x['requests'] for x in a))
