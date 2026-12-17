"""The rules of Pgx 2.6.0 go_9x9 for a batch of games (test_go9.py checks them against Pgx): area scoring with komi 7.5, a move that
repeats an earlier position (positional superko) loses, as does an illegal move; the game ends after two passes in a row or 162 moves.
The same state fields and the same results as Pgx for every legal move, in few small GPU kernels: no lax.cond (Pgx runs both sides of
four), the score only for the games that end, and the liberties of the chains summed once per move, since the state keeps for each
stone the only liberty of its chain (lib1), which the next move needs for its captures.
Players are named by colour, player 0 is black. Pgx draws which player is black: the name changes nothing in the game."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

N, P, MAX, KOMI = 9, 81, 162, 7.5
_x, _y = np.divmod(np.arange(P), N)
_nb = ((-1, 0), (1, 0), (0, -1), (0, 1))
ADJ = np.array([[(x + dx) * N + y + dy if 0 <= x + dx < N and 0 <= y + dy < N else P for dx, dy in _nb] for x, y in zip(_x, _y)] + [[P] * 4])  # P: none
NEAR = np.zeros((P + 1, P + 1), bool)                       # NEAR[a, p]: p is next to a; row and column P (the pass) are empty
NEAR[np.arange(P + 1)[:, None], ADJ] = True
NEAR = jnp.array(NEAR[:, :P])
ADJ = jnp.array(ADJ)
ZOBRIST = jax.random.randint(jax.random.PRNGKey(12345), (3, 19 * 19, 2), 0, 2 ** 31 - 1, jnp.uint32)[jnp.array([2, 0, 1]), :P]   # Pgx's, row = stone + 1


class State(NamedTuple):
    board: jax.Array                # int8 [B, 81]: 0 empty, +-(1 + the smallest point of the chain), + black
    lib1: jax.Array                 # int8 [B, 81]: for a stone whose chain has one liberty, that point; else -1
    history: jax.Array              # int8 [B, 8, 81]: the stones (+1 black, -1 white) of the last 8 positions, newest first; 2 before the game
    hashes: jax.Array               # uint32 [B, 162, 2]: Zobrist hash of the position after each move
    step_count: jax.Array          # int32 [B]: moves played
    passes: jax.Array               # int32 [B]: passes in a row
    ko: jax.Array                   # int32 [B]: the point that a simple ko forbids, -1 none
    legal_action_mask: jax.Array    # bool [B, 82]; all true when the game is over
    terminated: jax.Array           # bool [B]
    rewards: jax.Array              # float32 [B, 2], black and white: +-1 at the move that ends the game, else 0

    @property
    def current_player(self):
        return self.step_count % 2

    @property
    def observation(self):
        """bool [B, 9, 9, 17] as Pgx: own stones, the opponent's, for the 8 last positions, then 1 when white moves."""
        me = (1 - 2 * self.current_player)[..., None, None].astype(jnp.int8)
        planes = jnp.stack([self.history == me, self.history == -me], -2).reshape(*self.history.shape[:-2], 16, P)
        color = jnp.broadcast_to((self.current_player == 1)[..., None, None], planes.shape[:-2] + (1, P))
        return jnp.swapaxes(jnp.concatenate([planes, color], -2), -1, -2).reshape(*planes.shape[:-2], N, N, 17)


def init(keys):
    """New games, one for each key (the keys only give the number: Pgx used them to name the players)."""
    B = keys.shape[0]
    z = jnp.zeros(B, jnp.int32)
    return State(jnp.zeros((B, P), jnp.int8), jnp.full((B, P), -1, jnp.int8), jnp.full((B, 8, P), 2, jnp.int8),
                 jnp.zeros((B, MAX, 2), jnp.uint32), z, z, z - 1, jnp.ones((B, P + 1), bool), jnp.zeros(B, bool), jnp.zeros((B, 2)))


def _near(x):
    """[B, 81] -> for each point, the values of its 4 neighbours [B, 81, 4] (False/0 off the board)."""
    return jnp.concatenate([x, jnp.zeros_like(x[:, :1])], 1)[:, ADJ[:P]]


def _lib1(board):
    """For each stone, the only liberty of its chain, else -1. Pgx's test: over the chain's (stone, empty neighbour) pairs, the sum of the
    points + 1 squared equals the sum of their squares times the count only when all pairs name one point."""
    e, i = _near(board == 0), (ADJ[:P] + 1)
    n, s, q = e.sum(-1), (e * i).sum(-1), (e * i * i).sum(-1)
    same = (board[:, :, None] == board[:, None, :])
    n, s, q = [jnp.where(same, x[:, None, :], 0).sum(-1) for x in (n, s, q)]
    one = (board != 0) & (s * s == q * n) & (n > 0)
    return jnp.where(one, q // jnp.maximum(s, 1) - 1, -1).astype(jnp.int8)


def _rows(x):
    """bool [B, 81] -> int32 [B, 9], one bit for each column."""
    return (x.reshape(-1, N, N).astype(jnp.int32) << jnp.arange(N)).sum(-1)


def _fill(x, room):
    """Grows the point sets x (int32 rows [B, 9]) inside room until they stop growing (Pgx's _count_ji); 8 steps between two tests."""
    def grow(x):
        z = jnp.zeros_like(x[:, :1])
        return (x | (x << 1) & 511 | x >> 1 | jnp.concatenate([z, x[:, :-1]], 1) | jnp.concatenate([x[:, 1:], z], 1)) & room

    def body(c):
        x = c[0]
        for _ in range(8):
            x = grow(x)
        y = grow(x)
        return y, (y != x).any()
    return jax.lax.while_loop(lambda c: c[1], body, (x, (x != 0).any()))[0]


def _black_wins(board, end):
    """Area scoring with komi for the games where end is true: an empty point is a player's when its empty region touches none of the
    opponent's stones (for both when it touches no stone)."""
    empty, black, white = board == 0, board > 0, board < 0
    seeds = jnp.concatenate([_near(white).any(-1), _near(black).any(-1)]) & jnp.concatenate([empty, empty]) & jnp.concatenate([end, end])[:, None]
    reach = _fill(_rows(seeds), jnp.concatenate([_rows(empty)] * 2))
    near = jax.lax.population_count(reach).sum(-1).reshape(2, -1)        # empty points that touch white, black
    e = empty.sum(-1)
    return black.sum(-1) + e - near[0] - KOMI > white.sum(-1) + e - near[1]


def step(s, a):
    """One move in every game: a [B] in 0..80, 81 = pass. A finished game stays as it is, with rewards 0."""
    B = a.shape[0]
    b = jnp.arange(B)
    me = (1 - 2 * s.current_player).astype(jnp.int8)[:, None]
    stone = a < P
    illegal = ~s.legal_action_mask[b, a]
    # captures: the opponent's chains whose only liberty is a
    took = (s.board * me < 0) & (s.lib1 == a[:, None])
    one = took.sum(-1) == 1
    ko_shape = (~NEAR[a] | (s.board * me < 0)).all(-1)                   # every neighbour of a is the opponent's
    ko = jnp.where(stone & one & ko_shape, jnp.argmax(took, -1), -1)
    board = jnp.where(took, 0, s.board)
    # the new stone joins the own chains next to it; the joined chain takes the smallest label
    nb = board[b[:, None], ADJ[a].clip(0, P - 1)] * (ADJ[a] < P)
    nb = jnp.where(nb * me > 0, nb, 0)
    at = jnp.arange(P) == a[:, None]
    label = jnp.minimum(a + 1, jnp.where(nb != 0, jnp.abs(nb), 99).min(-1)).astype(jnp.int8)[:, None] * me
    join = at | ((board[:, :, None] == nb[:, None, :]) & (nb[:, None, :] != 0)).any(-1)
    board = jnp.where(join, label, board)
    # the position: history, hash, superko
    stones = jnp.sign(board)
    h = jax.lax.reduce(ZOBRIST[stones + 1, jnp.arange(P)], np.uint32(0), jax.lax.bitwise_xor, (1,))
    hashes = jnp.where((jnp.arange(MAX) == s.step_count[:, None])[..., None], h[:, None], s.hashes)
    psk = stone & ((hashes == h[:, None]).all(-1).sum(-1) > 1)
    passes = jnp.where(stone, 0, s.passes + 1)
    n = s.step_count + 1
    end = (passes >= 2) | psk | (n >= MAX) | illegal
    # legal moves of the next player: an empty point next to an empty point, an own chain with a second liberty, or an opponent's chain it takes
    lib1 = _lib1(board)
    ok = (board == 0) & _near((board == 0) | (board * me > 0) & (lib1 >= 0) | (board * me < 0) & (lib1 < 0)).any(-1)
    ok = ok & (jnp.arange(P) != ko[:, None])
    legal = jnp.concatenate([ok, jnp.ones((B, 1), bool)], 1) | end[:, None]
    win = jnp.where(psk | illegal, s.current_player == 1, _black_wins(board, end & ~psk & ~illegal))
    rewards = jnp.where(end[:, None], jnp.where(win[:, None], 1., -1.) * jnp.array([1., -1.]), 0.)
    new = State(board, lib1, jnp.concatenate([stones[:, None], s.history[:, :-1]], 1), hashes, n, passes, ko, legal, end, rewards)
    old = s._replace(rewards=jnp.zeros_like(s.rewards))
    return jax.tree.map(lambda x, y: jnp.where(s.terminated.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), old, new)
