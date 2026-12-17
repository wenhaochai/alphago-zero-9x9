"""go9 against Pgx 2.6.0 go_9x9 over random games: after every move the chain labels, legal moves, observation, hashes, end and rewards
are the same. Moves are random legal ones, a pass with weight `--pass_weight` against 1 for each point; in 1 move of 1000 an illegal move,
after which only the end and the rewards are compared (Pgx leaves a board that no one uses). Run: python agz9/test_go9.py [--games 10000]"""
import argparse, time
import jax, jax.numpy as jnp, numpy as np, pgx
import go9

p = argparse.ArgumentParser()
p.add_argument('--games', type=int, default=10000)
p.add_argument('--pass_weight', type=float, default=0.3)
p.add_argument('--seed', type=int, default=0)
cfg = p.parse_args()
env = pgx.make('go_9x9')
B = cfg.games


@jax.jit
def move(ps, gs, key):
    k1, k2, k3 = jax.random.split(key, 3)
    w = jnp.where(ps.legal_action_mask, 1., 0.).at[:, 81].multiply(cfg.pass_weight)
    a = jax.random.categorical(k1, jnp.log(w))
    bad = jax.random.categorical(k2, jnp.where(ps.legal_action_mask, -jnp.inf, 0.))         # an illegal move, where one exists
    a = jnp.where((jax.random.uniform(k3, (B,)) < 1e-3) & ~ps.legal_action_mask.all(-1), bad, a)
    was = ps.terminated
    ps2, gs2 = jax.vmap(env.step)(ps, a), go9.step(gs, a)
    illegal = ~ps.legal_action_mask[jnp.arange(B), a] & ~was
    return ps2, gs2, a, illegal


def check(ps, gs, bad):
    """Fields that differ, each with the games where it differs (games after an illegal move: only the end and the rewards)."""
    ps, gs = jax.tree.map(np.asarray, (ps, gs))
    col = ps._player_order                                            # Pgx's player of each colour
    rw = np.take_along_axis(ps.rewards, col, 1)                       # by colour
    same = dict(terminated=ps.terminated == gs.terminated, rewards=(rw == gs.rewards).all(1),
                current=col[np.arange(B), gs.current_player] == ps.current_player,
                board=(ps._x.board == gs.board).all(1) | bad, legal=(ps.legal_action_mask == gs.legal_action_mask).all(1) | bad,
                obs=(ps.observation == np.asarray(gs.observation)).all((1, 2, 3)) | bad, hashes=(ps._x.hash_history == gs.hashes).all((1, 2)) | bad,
                ko=(ps._x.ko == gs.ko) | bad | ps.terminated, steps=ps._step_count == gs.step_count)
    return {k: np.flatnonzero(~v)[:5] for k, v in same.items() if not v.all()}


key = jax.random.key(cfg.seed)
ps = jax.jit(jax.vmap(env.init))(jax.random.split(key, B))
gs = go9.init(jax.random.split(key, B))
bad = np.zeros(B, bool)
n = dict(moves=0, captures=0, superko=0, illegal=0, passes_end=0, time_end=0, ko=0)
t = time.time()
for ply in range(170):
    stones = np.abs(np.asarray(gs.board) != 0).sum(1)
    was = np.asarray(ps.terminated)
    ps, gs, a, illegal = move(ps, gs, jax.random.fold_in(key, ply))
    bad |= np.asarray(illegal)
    diff = check(ps, gs, bad)
    assert not diff, (ply, diff)
    a, live = np.asarray(a), ~was
    st = np.asarray(gs.board != 0).sum(1)
    n['moves'] += live.sum()
    n['captures'] += (live & (st < stones + (a < 81))).sum()
    n['ko'] += (live & (np.asarray(gs.ko) >= 0)).sum()
    end = np.asarray(gs.terminated) & live
    x = jax.tree.map(np.asarray, ps._x)
    n['superko'] += (end & x.is_psk).sum()
    n['illegal'] += (end & np.asarray(illegal)).sum()
    n['passes_end'] += (end & (x.consecutive_pass_count >= 2)).sum()
    n['time_end'] += (end & (x.step_count >= 162) & ~x.is_psk & (x.consecutive_pass_count < 2)).sum()
assert np.asarray(gs.terminated).all()
print(f'{B} games, the same as Pgx after every move ({time.time() - t:.0f} s):', {k: int(v) for k, v in n.items()})
assert n['superko'] > 0 and n['captures'] > 0 and n['ko'] > 0 and n['passes_end'] > 0 and n['time_end'] > 0
