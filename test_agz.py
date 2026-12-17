"""CPU tests: symmetry maps, the sign of values in the search, the game assembly, save and load. Run: python agz9/test_agz.py"""
import types
import jax, jax.numpy as jnp, numpy as np
import agz
from agz import *
from agz import _init, _step

key = jax.random.key(0)
# 1. symmetries: INV undoes SYM, and a legal-move map moves with the board
x = jnp.arange(82)
for k in range(8):
    assert (x[SYM[k]][INV[k]] == x).all()
st = _init(jax.random.split(key, 8))
for a in (3, 40, 12, 77):
    st = _step(st, jnp.full(8, a))
o = sym_obs(st.observation, jnp.arange(8))
occ = o[..., 0] | o[..., 1]
leg = jnp.take_along_axis(st.legal_action_mask, SYM, axis=1)[:, :81].reshape(8, 9, 9)
assert (occ == ~leg).all()
print('symmetry ok')


# 2. search with a blind net: black stones everywhere, black passes last -> a pass wins at once. The search must find it
class Blind:
    def apply(self, w, obs):
        return jnp.zeros((obs.shape[0], 82)).at[:, 81].set(4.), jnp.zeros(obs.shape[0])    # looks at the pass first


st = _init(jax.random.split(key, 4))
for a in (40, 81, 41, 81):                        # black 2 stones, white passes twice; black to move, the last move was a pass
    st = _step(st, jnp.full(4, a))
pi, v, q = jax.jit(lambda s, k: search(Blind(), {}, s, k, 200, 0.0, 1.5))(st, key)
print('pass wins for black:', pi[:, 81], 'root value', v)
assert (pi.argmax(-1) == 81).all() and (v > 0.3).all() and (q[:, 81] == 1).all()
st = _step(st, jnp.full(4, 42))                   # white to move, the last move was not a pass: white's pass lets black win by a pass
st2 = _step(_step(st, jnp.full(4, 81)), jnp.full(4, 43))
pi, v, q = jax.jit(lambda s, k: search(Blind(), {}, s, k, 400, 0.0, 1.5))(st2, key)
print('white to move:', pi[:, 81], 'root value', v, 'q of pass', q[:, 81])
assert (v < 0.05).all() and (q[:, 81] < 0).all()

# 2b. root noise: weight 0.25 on the legal moves only, whatever their number
for K in (1, 10, 41, 82):
    legal = jnp.zeros((2000, 82), bool).at[:, 82 - K:].set(True)
    lg = jnp.where(legal, jax.random.normal(key, legal.shape), LOW)
    p0, q = jax.nn.softmax(lg), jnp.exp(root_noise(lg, legal, jax.random.key(1), 0.25))
    extra = q - .75 * p0
    assert (jnp.abs(q.sum(-1) - 1) < 1e-4).all() and (q[~legal] == 0).all() and extra.min() > -1e-6 and (jnp.abs(extra.sum(-1) - .25) < 1e-4).all()
    top = (extra.max(-1) / .25).mean()
    ref = np.random.default_rng(0).dirichlet([0.13] * K, 20000).max(-1).mean() if K > 1 else 1.
    print(f'noise, {K} legal moves: mean largest part {top:.3f}, numpy {ref:.3f}')
    assert abs(top - ref) < 0.02

step1 = jax.jit(_step)
# 3. self-play with a small net, then the game assembly
cfg = types.SimpleNamespace(sims=8, cpuct=1.5, chunk=60, match=8)
mesh, rep, shard = devices()
net = Net(1, 8)
w = jax.device_put(net.init(key, jnp.zeros((1, 9, 9, 17))), rep)
play = make_selfplay(net, mesh, cfg)
state, full = jax.device_put((_init(jax.random.split(key, 6)), jnp.array([True, False] * 3)), shard)
k = keys_for(mesh, shard, 1)
buf, done = Games(6), []
for _ in range(6):
    state, full, k, rec = play(w, state, full, k, jnp.float32(-1.1))
    done += buf.add(jax.tree.map(np.asarray, rec))
print('games', len(done), 'lengths', [len(g['a']) for g in done])
assert len(done) >= 6
for g in done[:6]:                                 # replay the moves: same boards, same winner
    s = _init(jax.random.split(key, 1))
    for t, a in enumerate(g['a']):
        assert (np.unpackbits(g['obs'][t], count=81 * 17) == np.asarray(s.observation).reshape(-1)).all()
        legal = np.asarray(s.legal_action_mask[0])
        assert legal[int(a)] and abs(g['pi'][t].sum() - 1) < 0.02 and (g['pi'][t][~legal] == 0).all()
        mover = int(s.current_player[0])
        s = step1(s, jnp.array([a], jnp.int32))
    assert s.terminated[0] and s.rewards[0, mover] == g['z'][-1] and (g['z'][:-1] == -g['z'][1:]).all()
save_games('x_agz_test.npz', done)
back = load_games('x_agz_test.npz')
os.remove('x_agz_test.npz')
assert all((a['obs'] == b['obs']).all() and (a['z'] == b['z']).all() for a, b in zip(done, back))
print('game assembly ok')

# 4. the match, and a few training steps that must lower the loss
r = np.asarray(make_match(net, mesh, cfg)(w, w, keys_for(mesh, shard, 3)))
print('match', r.shape, r.ravel())
assert set(np.unique(r)) <= {-1., 1.}
tx = optax.trace(decay=0.9)
ts = (w['params'], w['batch_stats'], tx.init(w['params']))
train = make_train(net, tx)
win = Window(1000)
win.extend(done)
rng = np.random.default_rng(0)
ls = []
for i in range(60):
    ts, m = train(ts, *win.sample(rng, 256), jax.random.key(i), 1e-2)
    ls.append(float(m['loss']))
print('loss', ls[0], ls[-1])
assert ls[-1] < ls[0]
print('ALL OK')
