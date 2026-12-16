"""Does averaging the BatchNorm statistics over more batches repair a net? Statistics from games of STATS (batches of 512, random symmetry), errors on other games of TEST.
python bn_check.py TEST.npz STATS.npz BATCHES CKPT,BLOCKS,WIDTH ..."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jax, jax.numpy as jnp, numpy as np
from agz import *


def take(f, n, seed):
    g = load_games(f)[:6000]
    c = {k: np.concatenate([x[k] for x in g]) for k in ('obs', 'pi', 'z')}
    i = np.random.default_rng(seed).choice(len(c['z']), n, replace=False)
    return jnp.array(np.unpackbits(c['obs'][i], axis=-1)[:, :1377].reshape(-1, 9, 9, 17).astype(bool)), c['pi'][i].astype(np.float32), c['z'][i].astype(float)


test, K = take(sys.argv[1], 2048, 0), int(sys.argv[3])
stat = take(sys.argv[2], 512 * K, 1)[0]
for a in sys.argv[4:]:
    p, b, c = a.split(','); w = pickle.load(open(p, 'rb')); net = Net(int(b), int(c))
    err = jax.jit(lambda w, o: net.apply(w, o))
    one = jax.jit(lambda w, o: net.apply(w, o, train=True, mutable=['batch_stats'])[1]['batch_stats'])
    new = []
    for k in range(K):                             # the module mixes 5% of the batch into the old value: undo that to get the batch's own statistics
        o = sym_obs(stat[512 * k:512 * k + 512], jax.random.randint(jax.random.key(k), (512,), 0, 8))
        new.append(jax.tree.map(lambda n, old: (n - 0.95 * old) / 0.05, one(w, o), w['batch_stats']))
    fixed = {'params': w['params'], 'batch_stats': jax.tree.map(lambda *x: sum(x) / K, *new)}
    for name, u in (('saved', w), (f'{K} batches', fixed)):
        l, v = err(u, test[0]); lp = jax.nn.log_softmax(l)
        print(p[-9:-4], name, f'value error {float(((v - test[2]) ** 2).mean()):.3f}, policy loss {float(-(test[1] * lp).sum(-1).mean()):.3f}', flush=True)
