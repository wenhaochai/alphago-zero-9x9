"""CPU test of the whole loop with 4 devices: self-play with one thread for each device, then a cut after the games were saved, then resume. Run: python test_async.py DIR"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, JAX_PLATFORMS='cpu', XLA_FLAGS='--xla_force_host_platform_device_count=4')
def run(games, *more):
    r = subprocess.run([sys.executable, 'agz.py', '--out', str(d), '--blocks', '1', '--width', '8', '--sims', '8', '--boards', '64', '--iter_games', '80', '--games', str(games), '--window', '1000',
                        '--batch', '256', '--match', '8', '--warmup', '10', '--lr', '0', *more], env=env, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:]); assert r.returncode == (3 if more else 0)
    return [json.loads(l) for l in open(d / 'log.jsonl')]
L = run(160)
assert len(L) == 2 and L[-1]['n_games'] >= 160 and len(L[0]['moves']) == 4
(d / 'DONE').unlink()
f = np.load(d / 'games/00002.npz'); n = len(f['n'])                      # a game set for iteration 3 that is there before the start, as after a cut
(d / 'games/00003.npz').write_bytes((d / 'games/00002.npz').read_bytes())
(d / 'games/00004.npz.tmp').write_bytes(b'cut')                          # a cut in the middle of a save
L = run(L[-1]['n_games'] + n + 1)
assert L[2]['it'] == 3 and L[2]['new_games'] == n and L[2]['moves'] == [] and L[3]['it'] == 4 and L[3]['new_games'] >= 80
g = np.load(d / 'games/00004.npz')
assert g['n'].sum() == len(g['a']) == L[3]['new_pos'] and set(np.unique(g['z'])) <= {-1, 1}
cut = np.cumsum(g['n'])                                                  # the value target changes sign with every move, up to the end of each game
assert all((np.diff(z) != 0).all() for z in np.split(g['z'], cut[:-1]))
assert (np.unpackbits(g['obs'][np.r_[0, cut[:-1]]], axis=-1, count=81 * 17).reshape(-1, 81, 17)[..., :16] == 0).all()     # every game starts from the empty board
(d / 'DONE').unlink()
run(L[-1]['n_games'] + 80, '--stall', '0.5')                                # the first compile takes longer than this: the watch must end the program
import shutil, threading, time, types                                    # a cut between the games of iteration 2 and its training: iteration 3 must not play the same games again (--lr 0 keeps the best net the same, so a repeated seed shows)
e = Path(str(d) + '_cut'); (e / 'games').mkdir(parents=True); (e / 'ckpt').mkdir()
d = e
L = run(80)
keep = (e / 'state.pkl').read_bytes()
(e / 'DONE').unlink(); run(L[-1]['n_games'] + 1); (e / 'DONE').unlink()
(e / 'state.pkl').write_bytes(keep)
n2 = len(np.load(e / 'games/00002.npz')['n'])
run(L[-1]['n_games'] + n2 + 1)
def games(i):
    g = np.load(e / f'games/{i:05d}.npz')
    return {tuple(x) for x in np.split(g['a'], np.cumsum(g['n'])[:-1]) if len(x) > 20}
same = len(games(2) & games(3)); print('games of iteration 2 that come again in 3:', same, 'of', len(games(3)))
assert same == 0 and len(games(3)) > 50
code = """
import time, types, numpy as np, agz
s = agz.SelfPlay.__new__(agz.SelfPlay); s.cfg = types.SimpleNamespace(chunk=2, stall=1.0)
class G:
    def add(self, rec): return [0] * 10
def play(hang):
    def f(w, c, t):
        time.sleep(60 if hang else .05); return c, np.zeros(1)
    return f
import jax
s.gpus = [dict(play=play(i == 2), one=jax.devices()[0], open=G(), carry=(0,)) for i in range(4)]
s.run({}, -1., 40, lambda m, g: None)
"""
t0 = time.time(); r = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=50); print(r.stdout, r.stderr[-300:], r.returncode, f'{time.time() - t0:.0f}s')
assert r.returncode == 3                                                 # one GPU hangs, the others end the iteration: the watch must still end the program
print('ASYNC OK')
