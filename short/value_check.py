"""Value of a net against the results of games, by colour and stage; also with BatchNorm statistics of these positions (train mode). python value_check.py GAMES.npz CKPT,BLOCKS,WIDTH ..."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jax, jax.numpy as jnp, numpy as np
from agz import *
g = [x for x in load_games(sys.argv[1])[:3000]]
ply = np.concatenate([np.arange(len(x['z'])) for x in g]); z = np.concatenate([x['z'] for x in g]).astype(float); ob = np.concatenate([x['obs'] for x in g])
i = np.random.default_rng(0).choice(len(z), 2048, replace=False); ply, z = ply[i], z[i]
obs = jnp.array(np.unpackbits(ob[i], axis=-1)[:, :1377].reshape(-1, 9, 9, 17).astype(bool))
for a in sys.argv[2:]:
    p, b, c = a.split(','); w = pickle.load(open(p, 'rb')); net = Net(int(b), int(c))
    v = np.asarray(net.apply(w, obs)[1]); vt = np.asarray(net.apply(w, obs, train=True, mutable=['batch_stats'])[0][1])
    out = []
    for lo, hi in ((0, 10), (10, 30), (30, 200)):
        for col in (0, 1):
            m = (ply >= lo) & (ply < hi) & (ply % 2 == col); out.append(f'ply {lo}-{hi} {"bw"[col]}: v {v[m].mean():+.2f} z {z[m].mean():+.2f}')
    print(p[-9:-4], f'mse {((v - z) ** 2).mean():.3f}, with batch statistics {((vt - z) ** 2).mean():.3f};', '; '.join(out), flush=True)
