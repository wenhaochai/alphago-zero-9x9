"""Does the order of two nets depend on the number of simulations? A later net against an earlier one of the same run at 25, 100 and 400 simulations: 256 games from the empty board
(half with each colour, the first 8 moves drawn, as in the gate), all played to the end. python sims_check.py GPU GPUS OUT.jsonl"""
import json, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import *
from train import _init, _step

R = Path('runs')
P = [('calib/6x96-s100', 6, 96, '4>3 8>7 13>11 56>13'), ('ladder/r1-nogate-0', 4, 64, '21>5 12>5 21>12 5>2'), ('ladder/r1-base-0', 4, 64, '12>5 12>2 9>4'),
     ('calib/10x128-s100-lr0.05', 10, 128, '4>3 8>7 14>8'), ('grid/t1800-6x96-0', 6, 96, 'last>first')]


def game(net, sims, n=256):
    def run(wa, wb, key):
        key, k = jax.random.split(key)
        st, a_black = _init(jax.random.split(k, n)), jnp.arange(n) < n // 2

        def body(c):
            st, res, key, ply, length, passes = c
            key, k1, k2 = jax.random.split(key, 3)
            first, second = jax.tree.map(lambda x, y: jnp.where(ply % 2 == 0, x, y), wa, wb), jax.tree.map(lambda x, y: jnp.where(ply % 2 == 0, y, x), wa, wb)
            pi, _, _ = search(Pair(net), (first, second), st, k1, sims, 0.0, 1.5)
            a, mover, was, by_a = choose(pi, ply, k2), st.current_player, st.terminated, (ply % 2 == 0) == a_black
            nx = _step(st, a)
            res = jnp.where(was, res, nx.rewards[jnp.arange(n), mover] * jnp.where(by_a, 1., -1.))
            return nx, res, key, ply + 1, length + ~was, passes + jnp.stack([(~was & (a == 81) & by_a), (~was & (a == 81) & ~by_a)])
        out = jax.lax.while_loop(lambda c: ~c[0].terminated.all(), body, (st, jnp.zeros(n), key, jnp.int32(0), jnp.zeros(n, int), jnp.zeros((2, n), int)))
        return out[1], out[4], out[5]
    return jax.jit(run)


if __name__ == '__main__':
    tasks = [(d, b, c, p, s) for s in (25, 100, 400) for d, b, c, ps in P for p in ps.split()]
    fs = {}
    for d, b, c, p, s in tasks[int(sys.argv[1])::int(sys.argv[2])]:
        t, files = time.time(), sorted((R / d / 'ckpt').glob('*.pkl'))
        x, y = (files[-1], files[0]) if p == 'last>first' else [R / d / f'ckpt/{int(k):03d}.pkl' for k in p.split('>')]
        f = fs.setdefault((b, c, s), game(Net(b, c), s))
        r, length, passes = map(np.asarray, f(pickle.load(open(x, 'rb')), pickle.load(open(y, 'rb')), jax.random.key(0)))
        row = dict(run=d, pair=f'{x.stem}>{y.stem}', sims=s, win=float((r > 0).mean()), as_black=float((r[:128] > 0).mean()), as_white=float((r[128:] > 0).mean()),
                   length=float(length.mean()), passes=float(passes[0].mean()), passes_other=float(passes[1].mean()), seconds=time.time() - t)
        with open(sys.argv[3], 'a') as g:
            g.write(json.dumps(row) + '\n')
        print(row, flush=True)
