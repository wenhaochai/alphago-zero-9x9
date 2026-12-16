"""How often does a head of the net die (its relu gives 0 on every position, so it never learns again)? Trains on saved games in the rhythm of the calibration loop:
the window grows at the steps at which it grew in that run. python stab.py BLOCKS,WIDTH,LR,WARMUP,SEED ...    One JSON line for each run; STEPS limits the steps."""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agz import *

STEPS, BATCH = int(os.environ.get('STEPS', 3474)), int(os.environ.get('BATCH', 2048))
files = sorted(Path(os.environ.get('GAMES', 'runs/main/games')).glob('*.npz'))[:int(os.environ.get('FILES', 16))]
cols = [{k: d[k] for k in ('obs', 'pi', 'z')} for d in map(np.load, files)]
data = {k: np.concatenate([c[k] for c in cols]) for k in ('obs', 'pi', 'z')}
n = np.cumsum([len(c['z']) for c in cols])
del cols
phase = [(0, n[len(n) // 4 - 1]), (735, n[len(n) // 2 - 1]), (1666, n[3 * len(n) // 4 - 1]), (2565, n[-1])]          # from this step on, the first so many positions
test = jnp.unpackbits(jnp.array(data['obs'][np.random.default_rng(1).integers(0, n[-1], 512)]), axis=-1, count=81 * 17).reshape(-1, 9, 9, 17)
trains, looks = {}, {}
for a in sys.argv[1:]:
    b, c, lr, warm, seed = a.split(','); b, c, lr, warm, seed = int(b), int(c), float(lr), int(warm), int(seed)
    net, tx, t0 = Net(b, c), optax.trace(decay=0.9), time.time()
    w = net.init(jax.random.key(seed), jnp.zeros((1, 9, 9, 17)))
    ts = (w['params'], w['batch_stats'], tx.init(w['params']))
    if (b, c) not in trains:
        trains[b, c] = make_train(net, tx)

        @jax.jit
        def look(p, s, net=net, i=2 * b + 1):
            (logits, v), m = net.apply({'params': p, 'batch_stats': s}, test, capture_intermediates=True, mutable=['intermediates'])
            h = [(m['intermediates'][f'BatchNorm_{j}']['__call__'][0] > 0).mean() for j in (i, i + 1)]
            return h[0], h[1], logits.std(0).mean(), v.std()
        looks[b, c] = look
    rng, log, dead = np.random.default_rng((seed, 5)), [], None
    for s in range(STEPS):
        size = [x for t, x in phase if s >= t][-1]
        i = rng.integers(0, size, BATCH)
        ts, m = trains[b, c](ts, data['obs'][i], data['pi'][i], data['z'][i], jax.random.key(rng.integers(2 ** 31)), lr * min(1., (s + 1) / warm))
        if (s + 1) % 100 == 0:
            h = [float(x) for x in looks[b, c](ts[0], ts[1])]
            log.append([s + 1] + [round(x, 4) for x in h] + [round(float(m['policy_kl']), 3), round(float(m['value']), 3)])
            if h[2] < 1e-3 or h[3] < 1e-3:                       # the same output for every position
                dead = dead or s + 1
                if s + 1 - dead >= 300:
                    break
            else:
                dead = None
    print(json.dumps(dict(blocks=b, width=c, lr=lr, warmup=warm, seed=seed, dead=dead, what=None if not dead else 'policy' if log[-1][3] < 1e-3 else 'value', seconds=round(time.time() - t0), last=log[-1], log=log)), flush=True)
