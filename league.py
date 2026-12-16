"""Matches between any two players, a player being a net of any size with any number of simulations, and Elo ratings from them."""
import functools, json, pickle
import jax, jax.numpy as jnp, numpy as np
from scipy.optimize import minimize
from agz import *
from agz import _init, _step


class Player:
    def __init__(self, name, w, blocks, width, sims, cpuct=1.5):
        self.name, self.w = name, jax.device_put(w)
        net = Net(blocks, width)

        @jax.jit
        def move(w, state, key):
            k1, k2 = jax.random.split(key)
            if sims <= 1:                              # no search: the policy of the net
                logits, _ = evaluate(net, w, state, k1)
                pi = jax.nn.softmax(logits)
            else:
                pi, _, _ = search(net, w, state, k1, sims, 0.0, cpuct)
            b = jnp.arange(pi.shape[0])
            nx = _step(state, choose(pi, state._step_count, k2))
            return nx, nx.rewards[b, state.current_player]
        self.move = functools.partial(move, self.w)


def play(a, b, boards, seed):
    """a against b on an even number of boards, a black on half of them. Returns a's wins as black and as white."""
    key, wins = jax.random.key(seed), []
    for a_black in (True, False):
        key, k = jax.random.split(key)
        st, res, ply = _init(jax.random.split(k, boards // 2)), np.zeros(boards // 2), 0
        while not bool(st.terminated.all()):
            key, k = jax.random.split(key)
            was = np.asarray(st.terminated)
            a_moves = (ply % 2 == 0) == a_black
            st, r = (a if a_moves else b).move(st, k)
            res = np.where(was, res, np.asarray(r) * (1 if a_moves else -1))
            ply += 1
        assert (np.abs(res) == 1).all()
        wins.append(int((res > 0).sum()))
    return wins


def elo(rows, anchor=0):
    """rows: (i, j, wins of i as black, wins of i as white, games for each colour). Maximum likelihood with one number for the first-move advantage and a
    weak prior (one drawn game against a 0-rated player each), so that a player that wins or loses all its games stays finite."""
    n = 1 + max(max(r[0], r[1]) for r in rows)
    i, j, wb, ww, g = np.array(rows, float).T
    i, j, c = i.astype(int), j.astype(int), np.log(10) / 400

    def f(x):
        e, h = x[:-1], x[-1]
        d1, d2 = c * 100 * (e[i] - e[j] + h), c * 100 * (e[i] - e[j] - h)
        nll = lambda d, w: (w * np.logaddexp(0, -d) + (g - w) * np.logaddexp(0, d))
        prior = 0.5 * (np.logaddexp(0, c * 100 * e) + np.logaddexp(0, -c * 100 * e)).sum()
        return (nll(d1, wb) + nll(d2, ww)).sum() + prior
    x = minimize(f, np.zeros(n + 1), method='BFGS').x * 100
    return x[:-1] - x[anchor], x[-1]
