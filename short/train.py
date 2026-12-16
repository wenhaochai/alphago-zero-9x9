"""The loop of agz.py (AlphaGo Zero) with a time limit in place of a game limit; the learning rate falls tenfold at 57% and 86%
of the time. After every iteration it saves the best net atomically (best.pkl, net.json): what is in --out when the time is over is the result.
python train.py --out DIR --seconds N"""
import time

T0 = time.time()                       # the clock starts with the process
import argparse, json, os, sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agz import *
from agz import dump, _init, _step


class Pair:
    """Two nets in one batch: the first half of the boards belongs to the first net, the second half to the second."""

    def __init__(self, net):
        self.net = net

    def apply(self, w, obs):
        h = obs.shape[0] // 2
        a, b = self.net.apply(w[0], obs[:h]), self.net.apply(w[1], obs[h:])
        return jax.tree.map(lambda x, y: jnp.concatenate([x, y]), a, b)


def make_gate(net, cfg):
    """The match of agz.py (net a black on half of the boards, no noise, the first 8 moves drawn) on one GPU, a few moves in each call, with one search for both nets. It ends as soon as the
    decision is certain: more than 55% of all games won, or 45% lost. start(key) -> carry; step(a, b, carry) -> carry; carry[2] = games won and lost by a."""
    pair, n, a_black = Pair(net), cfg.match, jnp.arange(cfg.match) < cfg.match // 2

    def start(key):
        key, k = jax.random.split(key)
        return _init(jax.random.split(k, n)), jnp.zeros(n), jnp.zeros(2, int), key, jnp.int32(0)

    def step(wa, wb, c):
        def body(c):
            st, res, _, key, ply = c
            key, k1, k2 = jax.random.split(key, 3)
            first = jax.tree.map(lambda x, y: jnp.where(ply % 2 == 0, x, y), wa, wb)      # the mover on the boards where a is black
            second = jax.tree.map(lambda x, y: jnp.where(ply % 2 == 0, y, x), wa, wb)
            pi, _, _ = search(pair, (first, second), st, k1, cfg.sims, 0.0, cfg.cpuct)
            mover, was = st.current_player, st.terminated
            nx = _step(st, choose(pi, ply, k2))
            r = nx.rewards[jnp.arange(n), mover] * jnp.where((ply % 2 == 0) == a_black, 1., -1.)
            res = jnp.where(was, res, r)
            return nx, res, jnp.stack([(res > 0).sum(), (nx.terminated & (res < 0)).sum()]), key, ply + 1
        return jax.lax.while_loop(lambda x: (x[4] < c[4] + cfg.chunk) & ~decided(x[2], n), body, c)

    return jax.jit(start), jax.jit(step)


def decided(won_lost, n):
    return (won_lost[0] > 0.55 * n) | (won_lost[1] >= 0.45 * n) | (won_lost.sum() >= n)


class Play(SelfPlay):
    """Self-play on all GPUs, and the gate beside it as in the paper: while a candidate is open, GPU 0 plays its match and the others go on with self-play; a candidate that wins takes over at once.
    The match needs the simulations of self-play: at 25 in place of 100 a later net won 45% against an early one, at 100 it won 98% (with little search it passes too early)."""

    def __init__(self, net, cfg, seed, best, accept):
        super().__init__(net, cfg, seed)
        self.best, self.version, self.accept, self.cand, self.results, self.t_gate = best, 0, accept, None, [], 0.
        self.start, self.step, self.key = *make_gate(net, cfg), jax.random.key(seed + 99)

    def open_gate(self, it, w):
        self.key, k = jax.random.split(self.key)
        d = self.gpus[0]['one']
        self.cand = dict(it=it, w=w, a=jax.device_put(w, d), b=jax.device_put(self.best, d), c=jax.device_put(self.start(k), d), t=0.)

    def gate(self):
        """A few moves of the match."""
        g, t = self.cand, time.time()
        g['c'] = self.step(g['a'], g['b'], g['c'])
        r = np.asarray(g['c'][2])
        g['t'] += time.time() - t
        if decided(r, self.cfg.match):
            won = bool(r[0] > 0.55 * self.cfg.match)
            self.results.append(dict(gate_it=g['it'], win=float(r[0] / r.sum()), won=won, t_gate=g['t']))
            self.cand, self.t_gate = None, g['t']
            if won:
                self.best, self.version = g['w'], self.version + 1
                self.accept(g['it'], g['w'])

    def run(self, thr, want):
        """Plays until `want` games are finished."""
        got, lock, stop, errors, moves = [], threading.Lock(), threading.Event(), [], [0] * len(self.gpus)

        def loop(i, g):
            try:
                have, t = -1, jax.device_put(np.float32(thr), g['one'])
                while not stop.is_set():
                    if have != self.version:
                        have, wi = self.version, jax.device_put(self.best, g['one'])
                    if i == 0 and self.cand:
                        self.gate()
                        moves[0] += 1
                        continue
                    *carry, rec = g['play'](wi, *g['carry'], t)
                    g['carry'] = tuple(carry)
                    new = g['open'].add(jax.tree.map(np.asarray, rec))      # waits for this GPU only
                    with lock:
                        got.extend(new)
                        moves[i] += 1
                        if len(got) >= want:
                            stop.set()
            except BaseException as e:
                errors.append(e)
                stop.set()

        threads = [threading.Thread(target=loop, args=x, daemon=True) for x in enumerate(self.gpus)]
        [x.start() for x in threads]
        [x.join() for x in threads]
        if errors:
            raise errors[0]
        return got


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--seconds', type=float, required=True)
    p.add_argument('--blocks', type=int, default=10)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--sims', type=int, default=400)
    p.add_argument('--cpuct', type=float, default=1.5)
    p.add_argument('--boards', type=int, default=8192)
    p.add_argument('--chunk', type=int, default=2)
    p.add_argument('--iter_games', type=int, default=5000)
    p.add_argument('--window', type=int, default=100_000)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--ratio', type=float, default=1.4)
    p.add_argument('--lr', type=float, default=0.1, help='as in run.sh')
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--match', type=int, default=400, help='games of the gate; 0: no gate, every new net plays')
    p.add_argument('--bn', type=int, default=0, help='batches from which the BatchNorm statistics of each new net are computed anew; 0: the moving average of the training')
    p.add_argument('--seed', type=int, default=0)
    cfg = p.parse_args()
    out = Path(cfg.out)
    (out / 'ckpt').mkdir(parents=True, exist_ok=True)
    print(vars(cfg), flush=True)
    mesh, rep, shard = devices()
    net, tx = Net(cfg.blocks, cfg.width), optax.trace(decay=0.9)
    w = net.init(jax.random.key(cfg.seed), jnp.zeros((1, 9, 9, 17)))
    with open(out / 'net.json.tmp', 'w') as f:
        json.dump(dict(blocks=cfg.blocks, width=cfg.width), f)
    os.replace(out / 'net.json.tmp', out / 'net.json')
    dump(out / 'best.pkl', w)
    ts = jax.device_put((w['params'], w['batch_stats'], tx.init(w['params'])), rep)
    buf, recent = Games(cfg.boards, cfg.window), deque(maxlen=20000)
    meta = dict(it=0, steps=0, thr=-1.1, debt=0.)
    train = make_train(net, tx)

    @jax.jit
    def bn_stats(params, stats, obs, key):
        """The statistics of one batch alone (the module mixes 5% of it into the old value). The moving average lags behind weights that move fast: at lr 0.1 it raised the value error of the main run's nets by 8 to 35%."""
        obs = sym_obs(jnp.unpackbits(obs, axis=-1, count=81 * 17).reshape(-1, 9, 9, 17), jax.random.randint(key, (obs.shape[0],), 0, 8))
        new = net.apply({'params': params, 'batch_stats': stats}, obs, train=True, mutable=['batch_stats'])[1]['batch_stats']
        return jax.tree.map(lambda n, old: (n - 0.95 * old) / 0.05, new, stats)

    rng = np.random.default_rng(cfg.seed + 1)

    def accept(it, w):
        dump(out / 'best.pkl', w)
        dump(out / f'ckpt/{it:03d}.pkl', w)

    selfplay = Play(net, cfg, cfg.seed + 1, jax.tree.map(np.asarray, w), accept)
    last = 0.
    while time.time() - T0 + 1.2 * last + 1.3 * selfplay.t_gate < cfg.seconds:              # no iteration that cannot end in time, with the match of its net
        t, it = time.time(), meta['it'] + 1
        # the first iteration waits for a game on every board: the first games to end are the short ones
        got = selfplay.run(meta['thr'], cfg.iter_games if it > 1 else max(cfg.iter_games, cfg.boards))
        t_play = time.time() - t
        pos0 = buf.n_pos
        buf.extend(got)
        recent.extend(got)
        meta['thr'] = resign_threshold(recent, meta['thr'])
        buf.freeze()
        f = (time.time() - T0) / cfg.seconds
        lr = cfg.lr * (1 if f < 0.57 else 0.1 if f < 0.86 else 0.01)
        meta['debt'] += (buf.n_pos - pos0) * cfg.ratio / cfg.batch
        n = int(meta['debt'])
        meta['debt'] -= n
        for _ in range(n):
            o, pi, z = jax.device_put(buf.sample(rng, cfg.batch), shard)
            ts, m = train(ts, o, pi, z, jax.random.key(rng.integers(2 ** 31)), lr * min(1., (meta['steps'] + 1) / cfg.warmup))
            meta['steps'] += 1
        loss = {k: float(v) for k, v in m.items()} if n else {}
        t_train = time.time() - t - t_play
        last = time.time() - t
        end = time.time() - T0 + 1.2 * last + 1.3 * selfplay.t_gate >= cfg.seconds
        if end or not selfplay.cand:
            stats = ts[1]
            if cfg.bn:
                new = [bn_stats(ts[0], ts[1], jax.device_put(buf.sample(rng, cfg.batch)[0], shard), jax.random.key(1000 * it + k)) for k in range(cfg.bn)]
                stats = jax.tree.map(lambda *x: sum(x) / cfg.bn, *new)
            cand = jax.tree.map(np.asarray, {'params': ts[0], 'batch_stats': stats})
            if cfg.match:
                selfplay.open_gate(it, cand)                 # the last net replaces a candidate whose match is not over
            else:
                selfplay.best, selfplay.version = cand, selfplay.version + 1
                accept(it, cand)
        while end and selfplay.cand and time.time() - T0 < cfg.seconds - 3:
            selfplay.gate()
        meta['it'] = it
        row = dict(it=it, games=buf.n_games, pos=buf.n_pos, steps=meta['steps'], lr=lr, nets=selfplay.version, gates=selfplay.results, thr=meta['thr'], elapsed=time.time() - T0, t_play=t_play, t_train=t_train,
                   length=float(np.mean([len(g['a']) for g in got])), black=float(np.mean([g['z'][0] > 0 for g in got])),
                   resigned=float(np.mean([g['resign'] for g in got])), **loss)
        with open(out / 'log.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(f'it {it} games {buf.n_games} steps {meta["steps"]} lr {lr:g} nets {selfplay.version} gates {[(g["gate_it"], round(g["win"], 2), round(g["t_gate"])) for g in selfplay.results]} {last:.0f}s elapsed {time.time() - T0:.0f}s', flush=True)
        selfplay.results = []


if __name__ == '__main__':
    main()
