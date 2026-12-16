"""AlphaGo Zero (Silver et al. 2017, Nature) on a 9x9 board, in JAX: Pgx plays Go on the GPU, Mctx runs a batch of searches.

Kept from the paper: random start, self-play only; 17 input planes; one residual net with a policy and a value output; loss
(z-v)^2 - pi log p + 1e-4 |w|^2; SGD with momentum 0.9; PUCT with Q = 0 for a move not yet tried; Dirichlet noise at the root (0.25);
a random one of the 8 symmetries at each net evaluation and for each training sample; tau = 1 for the first moves, then the most
visited move; resignation with 10% of the games played to the end; self-play by the best net, which a new net replaces only when it
wins 55% of a match; about 1.4 training samples per self-play position.
Changed, all because of the board or the engine (README.md lists them with reasons): Dirichlet alpha 0.03 -> 0.13, tau = 1 for 8 moves
and not 30, fewer simulations, a smaller game window, a first learning rate of 0.1 and not 0.01 (a run 14 times shorter; lr_test.sh), no reuse of the search tree, synchronous phases, a move that
repeats a position loses the game, games end after 162 moves.
"""
import argparse, functools, json, os, pickle, threading, time
from collections import deque
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import mctx
import numpy as np
import optax
import pgx
from jax.sharding import NamedSharding, PartitionSpec as P

env = pgx.make('go_9x9')
A, S = env.num_actions, 9                      # 81 points and pass
_step, _init = jax.vmap(env.step), jax.vmap(env.init)
LOW = -1e9


class Net(nn.Module):
    blocks: int = 10
    width: int = 128

    @nn.compact
    def __call__(self, x, train=False):
        conv = functools.partial(nn.Conv, use_bias=False, dtype=jnp.bfloat16)
        bn = functools.partial(nn.BatchNorm, use_running_average=not train, momentum=0.95, dtype=jnp.bfloat16)
        x = nn.relu(bn()(conv(self.width, (3, 3))(x.astype(jnp.bfloat16))))
        for _ in range(self.blocks):
            y = nn.relu(bn()(conv(self.width, (3, 3))(x)))
            y = bn()(conv(self.width, (3, 3))(y))
            x = nn.relu(x + y)
        p = nn.relu(bn()(conv(2, (1, 1))(x))).reshape(x.shape[0], -1)
        p = nn.Dense(A)(p.astype(jnp.float32))
        v = nn.relu(bn()(conv(1, (1, 1))(x))).reshape(x.shape[0], -1)
        v = nn.relu(nn.Dense(self.width)(v.astype(jnp.float32)))
        return p, jnp.tanh(nn.Dense(1)(v))[:, 0]


# ---- the 8 symmetries of the board
_g = np.arange(81).reshape(9, 9)
_syms = [np.rot90(h, k) for h in (_g, _g[:, ::-1]) for k in range(4)]
SYM = jnp.array(np.stack([np.append(s.reshape(-1), 81) for s in _syms]))            # new[i] = old[SYM[k, i]]
INV = jnp.array(np.stack([np.argsort(np.append(s.reshape(-1), 81)) for s in _syms]))


def sym_obs(obs, k):
    f = obs.reshape(obs.shape[0], 81, -1)
    return jnp.take_along_axis(f, SYM[k][:, :81, None], axis=1).reshape(obs.shape)


def evaluate(net, w, state, key):
    """Policy logits (illegal moves at LOW) and value for the player to move, through one random symmetry per position."""
    k = jax.random.randint(key, (state.observation.shape[0],), 0, 8)
    logits, v = net.apply(w, sym_obs(state.observation, k))
    logits = jnp.take_along_axis(logits, INV[k], axis=1)
    logits = logits - logits.max(-1, keepdims=True)
    return jnp.where(state.legal_action_mask, logits, LOW), v


def _recurrent(net, w, key, action, state):
    b = jnp.arange(action.shape[0])
    mover = state.current_player
    state = _step(state, action)
    logits, v = evaluate(net, w, state, key)
    # Below a finished game every value counts 0, but mctx still grows the tree there. A flat prior keeps that part shallow: with the net's peaked prior each visit
    # went one level deeper, and the whole batch waits for the deepest tree (moves after move 75 took 4 times as long).
    logits = jnp.where(state.terminated[:, None], 0., logits)
    return mctx.RecurrentFnOutput(reward=state.rewards[b, mover], discount=jnp.where(state.terminated, 0., -1.),
                                  prior_logits=logits, value=jnp.where(state.terminated, 0., v)), state


def _q(tree, node):
    """The raw Q, 0 for a move not yet tried; an illegal move is never chosen."""
    return jnp.where(tree.children_prior_logits[node] > LOW / 10, tree.qvalues(node), LOW)


def root_noise(logits, legal, key, eps, alpha=0.13):
    """The paper's root prior (1 - eps) p + eps Dir(alpha) over the LEGAL moves. mctx draws the noise over all 82 moves and then drops the illegal ones, which leaves
    a weight of about 0.14 instead of 0.25 when half of the moves are legal (the first two iterations of the main run were played that way)."""
    n = jax.nn.softmax(jnp.where(legal, jax.random.loggamma(key, alpha, logits.shape), -jnp.inf))
    p = (1 - eps) * jax.nn.softmax(logits) + eps * n
    return jnp.where(legal, jnp.log(jnp.maximum(p, 1e-30)), LOW)


def search(net, w, state, key, sims, noise, cpuct):
    k1, k2, k3 = jax.random.split(key, 3)
    logits, v = evaluate(net, w, state, k1)
    if noise:
        logits = root_noise(logits, state.legal_action_mask, k3, noise)
    out = mctx.muzero_policy(params=w, rng_key=k2, root=mctx.RootFnOutput(prior_logits=logits, value=v, embedding=state),
                             recurrent_fn=functools.partial(_recurrent, net), num_simulations=sims,
                             invalid_actions=~state.legal_action_mask, qtransform=_q, dirichlet_fraction=0.0,
                             pb_c_init=cpuct, pb_c_base=1e9, temperature=1.0)
    t = out.search_tree
    q = t.children_rewards[:, 0] + t.children_discounts[:, 0] * t.children_values[:, 0]
    return out.action_weights, t.node_values[:, 0], q


def choose(pi, ply, key, warm=8):
    return jnp.where(ply < warm, jax.random.categorical(key, jnp.log(pi + 1e-12)), jnp.argmax(pi, -1))


def make_selfplay(net, mesh, cfg):
    def one(w, state, full, key, thr):
        """cfg.chunk moves on every board of this device."""
        key = jax.random.wrap_key_data(key[0])

        def move(c, _):
            state, full, key = c
            key, k1, k2, k3, k4 = jax.random.split(key, 5)
            pi, v, q = search(net, w, state, k1, cfg.sims, 0.25, cfg.cpuct)
            a = choose(pi, state._step_count, k2)
            b = jnp.arange(a.shape[0])
            resign = (v < thr) & (q[b, jnp.argmax(pi, -1)] < thr) & ~full
            nxt = _step(state, a)
            done = nxt.terminated | resign
            z = jnp.where(resign, -1., nxt.rewards[b, state.current_player])
            rec = dict(obs=jnp.packbits(state.observation.reshape(b.shape[0], -1), axis=-1), pi=pi.astype(jnp.float16),
                       a=a.astype(jnp.uint8), v=v.astype(jnp.float16), done=done, z=z.astype(jnp.int8), full=full, resign=resign)
            fresh = _init(jax.random.split(k3, b.shape[0]))
            pick = lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)
            full = jnp.where(done, jax.random.uniform(k4, done.shape) < 0.1, full)
            return (jax.tree.map(pick, fresh, nxt), full, key), rec

        (state, full, key), rec = jax.lax.scan(move, (state, full, key), None, length=cfg.chunk)
        return state, full, jax.random.key_data(key)[None], rec

    return jax.jit(jax.shard_map(one, mesh=mesh, check_vma=False, in_specs=(P(), P('d'), P('d'), P('d'), P()),
                                 out_specs=(P('d'), P('d'), P('d'), P(None, 'd'))))


def make_match(net, mesh, cfg):
    def one(wa, wb, key):
        """Net a against net b: on half of the boards a is black. Returns the results for a, one for each board."""
        key = jax.random.wrap_key_data(key[0])
        key, k = jax.random.split(key)
        n = cfg.match // mesh.size // 2
        st = [_init(jax.random.split(x, n)) for x in jax.random.split(k)]            # [a is black, b is black]
        res = [jnp.zeros(n), jnp.zeros(n)]

        def body(c):
            st, res, key, ply = c
            key, *ks = jax.random.split(key, 5)
            even = ply % 2 == 0
            new, out = [], []
            for g in (0, 1):
                a_moves = even if g == 0 else ~even
                w = jax.tree.map(lambda x, y: jnp.where(a_moves, x, y), wa, wb)
                pi, _, _ = search(net, w, st[g], ks[g], cfg.sims, 0.0, cfg.cpuct)
                mover = st[g].current_player
                was = st[g].terminated
                nx = _step(st[g], choose(pi, ply, ks[2 + g]))
                r = nx.rewards[jnp.arange(n), mover] * jnp.where(a_moves, 1., -1.)
                out.append(jnp.where(was, res[g], r))
                new.append(nx)
            return new, out, key, ply + 1

        def go(c):
            return ~jnp.all(jnp.stack([s.terminated.all() for s in c[0]]))

        _, res, _, _ = jax.lax.while_loop(go, body, (st, res, key, jnp.int32(0)))
        return jnp.stack(res)[None]

    return jax.jit(jax.shard_map(one, mesh=mesh, check_vma=False, in_specs=(P(), P(), P('d')), out_specs=P('d')))


def make_train(net, tx):
    def loss_fn(params, stats, obs, pi, z):
        (logits, v), upd = net.apply({'params': params, 'batch_stats': stats}, obs, train=True, mutable=['batch_stats'])
        lp = -(pi * jax.nn.log_softmax(logits)).sum(-1).mean()
        ent = -(pi * jnp.log(pi + 1e-12)).sum(-1).mean()
        lv = ((z - v) ** 2).mean()
        l2 = sum((p ** 2).sum() for p in jax.tree.leaves(params))
        acc = (logits.argmax(-1) == pi.argmax(-1)).mean()
        return lv + lp + 1e-4 * l2, (upd['batch_stats'], dict(policy=lp, policy_kl=lp - ent, value=lv, l2=l2, top1=acc))

    @jax.jit
    def step(ts, obs, pi, z, key, lr):
        params, stats, opt = ts
        k = jax.random.randint(key, (z.shape[0],), 0, 8)
        obs = jnp.unpackbits(obs, axis=-1, count=81 * 17).reshape(-1, 9, 9, 17)
        obs = sym_obs(obs, k)
        pi = jnp.take_along_axis(pi.astype(jnp.float32), SYM[k], axis=1)
        (loss, (stats, m)), g = jax.value_and_grad(loss_fn, has_aux=True)(params, stats, obs, pi, z.astype(jnp.float32))
        upd, opt = tx.update(g, opt, params)
        params = optax.apply_updates(params, jax.tree.map(lambda u: -lr * u, upd))
        return (params, stats, opt), dict(m, loss=loss, gnorm=optax.global_norm(g))
    return step


class Games:
    """Turns chunks of moves into finished games, and holds the window of recent games."""

    def __init__(self, boards, window):
        self.open = [[] for _ in range(boards)]
        self.window, self.games = window, deque()
        self.n_games = self.n_pos = 0
        self.cache = None

    def add(self, rec):
        """rec: arrays (moves, boards, ...). Returns the finished games, each a dict of arrays over its moves."""
        out, T = [], rec['done'].shape[0]
        for b in range(rec['done'].shape[1]):
            start = 0
            for t in np.flatnonzero(rec['done'][:, b]):
                parts = self.open[b] + [{k: rec[k][start:t + 1, b] for k in ('obs', 'pi', 'a', 'v')}]
                g = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                n = len(g['a'])
                g['z'] = (int(rec['z'][t, b]) * (-1) ** (n - 1 - np.arange(n))).astype(np.int8)
                g['full'], g['resign'] = bool(rec['full'][t, b]), bool(rec['resign'][t, b])
                out.append(g)
                self.open[b], start = [], t + 1
            if start < T:
                self.open[b].append({k: rec[k][start:, b].copy() for k in ('obs', 'pi', 'a', 'v')})
        self.extend(out)
        return out

    def extend(self, games):
        self.games.extend(games)
        self.n_games += len(games)
        self.n_pos += sum(len(g['a']) for g in games)
        while len(self.games) > self.window:
            self.games.popleft()

    def freeze(self):
        self.cache = {k: np.concatenate([g[k] for g in self.games]) for k in ('obs', 'pi', 'z')}

    def sample(self, rng, n):
        i = rng.integers(0, len(self.cache['z']), n)
        return self.cache['obs'][i], self.cache['pi'][i], self.cache['z'][i]


def save_games(path, games):
    n = np.array([len(g['a']) for g in games], np.int16)
    d = {k: np.concatenate([g[k] for g in games]) for k in ('obs', 'pi', 'a', 'v', 'z')}
    with open(str(path) + '.tmp', 'wb') as f:                  # a name that no *.npz pattern finds, should a cut leave it there
        np.savez(f, n=n, full=np.array([g['full'] for g in games]), resign=np.array([g['resign'] for g in games]), **d)
    os.replace(str(path) + '.tmp', path)


def load_games(path):
    d = np.load(path)
    cut = np.cumsum(d['n'])[:-1]
    cols = {k: np.split(d[k], cut) for k in ('obs', 'pi', 'a', 'v', 'z')}
    return [dict({k: cols[k][i] for k in cols}, full=bool(d['full'][i]), resign=bool(d['resign'][i])) for i in range(len(d['n']))]


def dump(path, x):
    with open(str(path) + '.tmp', 'wb') as f:
        pickle.dump(jax.tree.map(lambda a: np.asarray(a) if isinstance(a, jax.Array) else a, x), f)
    os.replace(str(path) + '.tmp', path)


def resign_threshold(recent, thr):
    """The highest threshold at which fewer than 5% of the games played to the end would have been resigned by their winner."""
    full = [g for g in recent if g['full']]
    if len(full) < 200:
        return thr
    worst = np.sort([g['v'][g['z'] > 0].min() if (g['z'] > 0).any() else 1. for g in full])    # the winner's lowest value in each game
    return float(np.clip(worst[int(0.05 * len(worst))], -0.99, -0.8))


def devices():
    mesh = jax.make_mesh((jax.device_count(),), ('d',))
    return mesh, NamedSharding(mesh, P()), NamedSharding(mesh, P('d'))


def keys_for(mesh, shard, seed):
    return jax.device_put(jax.random.key_data(jax.random.split(jax.random.key(seed), mesh.size)), shard)


class SelfPlay:
    """Self-play with one thread for each GPU. Each GPU goes on at its own speed: a slow one (another program on it, one deep search tree) does not hold the others."""

    def __init__(self, net, cfg, seed):
        devs, rng = jax.devices(), np.random.default_rng(seed)
        self.n, self.cfg, self.gpus = cfg.boards // len(devs), cfg, []
        for i, d in enumerate(devs):
            mesh = jax.make_mesh((1,), ('d',), devices=[d])
            one, shard = NamedSharding(mesh, P()), NamedSharding(mesh, P('d'))
            state = jax.device_put(jax.jit(_init)(jax.random.split(jax.random.fold_in(jax.random.key(seed), i), self.n)), shard)
            self.gpus.append(dict(play=make_selfplay(net, mesh, cfg), one=one, open=Games(self.n, 0),
                                  carry=(state, jax.device_put(rng.random(self.n) < 0.1, shard), keys_for(mesh, shard, seed + 1 + i))))

    def run(self, w, thr, want, say):
        """Plays until `want` games are finished. Returns them, and the moves that each GPU made on each board."""
        got, lock, stop, errors = [], threading.Lock(), threading.Event(), []
        w, moves = jax.tree.map(np.asarray, w), [0] * len(self.gpus)

        def loop(i, g):
            try:
                wi, t = jax.device_put(w, g['one']), jax.device_put(np.float32(thr), g['one'])
                while not stop.is_set():
                    *carry, rec = g['play'](wi, *g['carry'], t)
                    g['carry'] = tuple(carry)
                    rec = jax.tree.map(np.asarray, rec)                # waits for this GPU only
                    new = g['open'].add(rec)
                    with lock:
                        got.extend(new)
                        moves[i] += self.cfg.chunk
                        if len(got) >= want:
                            stop.set()
                        if i == 0 and moves[0] % 8 == 0:
                            say(moves, got)
            except BaseException as e:
                errors.append(e)
                stop.set()

        threads = [threading.Thread(target=loop, args=x, daemon=True) for x in enumerate(self.gpus)]
        for x in threads:
            x.start()
        last, seen = [time.time()] * len(moves), list(moves)
        while any(x.is_alive() for x in threads):
            time.sleep(.2)
            now = time.time()
            last = [now if m != n else l for m, n, l in zip(moves, seen, last)]
            seen = list(moves)
            if any(x.is_alive() and now - l > self.cfg.stall for x, l in zip(threads, last)):      # a thread that hangs in the driver cannot be stopped: end the program
                print(f'STALL: no move for {self.cfg.stall} s on one GPU, moves {moves}', flush=True)
                os._exit(3)
        if errors:
            raise errors[0]
        return got, moves


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--blocks', type=int, default=10)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--sims', type=int, default=400)
    p.add_argument('--cpuct', type=float, default=1.5)
    p.add_argument('--boards', type=int, default=8192, help='all devices together')
    p.add_argument('--chunk', type=int, default=2, help='moves in one call; at the end of an iteration a GPU waits at most this long for the others')
    p.add_argument('--iter_games', type=int, default=5000)
    p.add_argument('--games', type=int, default=1_000_000)
    p.add_argument('--window', type=int, default=100_000)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--ratio', type=float, default=1.4, help='training samples for each self-play position')
    p.add_argument('--lr', type=float, default=1e-2, help='the first of three values, each a tenth of the one before')
    p.add_argument('--warmup', type=int, default=1000, help='steps over which the learning rate rises to --lr')
    p.add_argument('--match', type=int, default=400)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--stall', type=float, default=600, help='exit with an error when a GPU makes no move for this many seconds')
    p.add_argument('--hours', type=float, default=1e9, help='stop and exit 99 (to be resumed) after this time')
    cfg = p.parse_args()
    t0 = time.time()
    out = Path(cfg.out)
    (out / 'ckpt').mkdir(parents=True, exist_ok=True)
    (out / 'games').mkdir(exist_ok=True)
    mesh, rep, shard = devices()
    cfg.match = -(-cfg.match // (2 * mesh.size)) * 2 * mesh.size
    net = Net(cfg.blocks, cfg.width)
    tx = optax.trace(decay=0.9)
    w = net.init(jax.random.key(cfg.seed), jnp.zeros((1, 9, 9, 17)))
    ts = (w['params'], w['batch_stats'], tx.init(w['params']))
    best = w
    buf = Games(cfg.boards, cfg.window)
    meta = dict(it=0, steps=0, thr=-1.1, debt=0., n_games=0, n_pos=0, best_it=0)
    if (out / 'state.pkl').exists():
        d = pickle.load(open(out / 'state.pkl', 'rb'))
        ts, best, meta = d['ts'], d['best'], d['meta']
        need, files = cfg.window, []
        for f in sorted((out / 'games').glob('*.npz'), reverse=True):
            if int(f.stem) > meta['it']:
                continue
            files.append(f)
            need -= len(np.load(f)['n'])
            if need <= 0:
                break
        for f in reversed(files):
            buf.extend(load_games(f))
        buf.n_games, buf.n_pos = meta['n_games'], meta['n_pos']
        print('resumed', meta, flush=True)
    else:
        dump(out / 'ckpt' / '00000.pkl', best)
        json.dump(vars(cfg), open(out / 'config.json', 'w'), indent=1)
    ts, best = jax.device_put(ts, rep), jax.device_put(best, rep)
    match, train = make_match(net, mesh, cfg), make_train(net, tx)
    seed = cfg.seed + 1000 * (meta['it'] + 1) + 500 * (out / 'games' / f"{meta['it'] + 1:05d}.npz").exists()      # those games came from the seed without 500: not the same games again
    rng = np.random.default_rng(seed)
    selfplay = SelfPlay(net, cfg, seed)
    recent = deque(buf.games, maxlen=20000)

    while buf.n_games < cfg.games:
        it = meta['it'] + 1
        t = time.time()
        path, pos0, moves = out / 'games' / f'{it:05d}.npz', buf.n_pos, []
        if path.exists():                                  # a cut came after the games of this iteration were saved and before its training ended
            got = load_games(path)
            print(f'it {it}: {len(got)} saved games used', flush=True)
        else:
            got, moves = selfplay.run(best, meta['thr'], cfg.iter_games, lambda m, g: print(
                f'it {it} move {m[0]} games {len(g)} length {np.mean([len(x["a"]) for x in g]) if g else 0:.0f} {time.time() - t:.0f}s moves {min(m)}-{max(m)}', flush=True))
        buf.extend(got)
        recent.extend(got)
        t_play = time.time() - t
        if moves:
            save_games(path, got)
        meta['thr'] = resign_threshold(recent, meta['thr'])
        new_pos = buf.n_pos - pos0
        # training
        t = time.time()
        buf.freeze()
        lr = cfg.lr * (1 if buf.n_games < 0.57 * cfg.games else 0.1 if buf.n_games < 0.86 * cfg.games else 0.01)     # the paper: 400k, 600k of 700k steps
        meta['debt'] += new_pos * cfg.ratio / cfg.batch
        n, ms = int(meta['debt']), []
        meta['debt'] -= n
        for _ in range(n):
            o, pi, z = jax.device_put(buf.sample(rng, cfg.batch), shard)
            ts, m = train(ts, o, pi, z, jax.random.key(rng.integers(2 ** 31)), lr * min(1., (meta['steps'] + 1) / cfg.warmup))
            ms.append(m)
            meta['steps'] += 1
        m = {k: float(np.mean([float(x[k]) for x in ms])) for k in ms[0]} if ms else {}
        t_train = time.time() - t
        # the match against the best net
        t = time.time()
        cand = jax.device_put({'params': ts[0], 'batch_stats': ts[1]}, rep)
        r = np.asarray(match(cand, best, keys_for(mesh, shard, seed + 7 * it)))
        win = float((r > 0).mean())
        if win > 0.55:
            best, meta['best_it'] = cand, it
        t_match = time.time() - t
        meta.update(it=it, n_games=buf.n_games, n_pos=buf.n_pos)
        dump(out / 'ckpt' / f'{it:05d}.pkl', cand)
        dump(out / 'state.pkl', dict(ts=ts, best=best, meta=meta))
        L = np.array([len(g['a']) for g in got])
        log = dict(meta, time=time.time(), win=win, win_black=float((r[:, 0] > 0).mean()), win_white=float((r[:, 1] > 0).mean()),
                   new_games=len(got), new_pos=new_pos, length=float(L.mean()), capped=float((L >= 162).mean()),
                   resigned=float(np.mean([g['resign'] for g in got])), black=float(np.mean([g['z'][0] > 0 for g in got])),
                   moves=moves, t_play=t_play, t_train=t_train, t_match=t_match, lr=lr, **m)
        with open(out / 'log.jsonl', 'a') as f:
            f.write(json.dumps(log) + '\n')
        print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in log.items() if k != 'time'), flush=True)
        if time.time() - t0 > cfg.hours * 3600:
            raise SystemExit(99)
    (out / 'DONE').write_text('done\n')


if __name__ == '__main__':
    main()
