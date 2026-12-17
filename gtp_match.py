"""A net with search against a GTP program (GNU Go, KataGo) on 9x9, area scoring, komi 7.5, many games at once. One JSON line with the result.

The program plays in its own process per game; the board here (Pgx) is the referee, so both sides are scored by Tromp-Taylor counting. Suicide is illegal
here, so KataGo gets `suicide false` (Tromp-Taylor allows it for several stones: 4 of 11 matches stopped at such a move). GNU Go gets
--capture-all-dead, since a dead stone left on the board counts as alive.
"""
import argparse, json, pickle, subprocess, time
from agz import *
from agz import _init, _step

ENGINES = 'go-engines'
COL = 'ABCDEFGHJ'


def vertex(a):
    return 'pass' if a == 81 else f'{COL[a % 9]}{9 - a // 9}'


def action(v):
    v = v.strip().upper()
    return 81 if v == 'PASS' else (9 - int(v[1:])) * 9 + COL.index(v[0])


class GTP:
    def __init__(self, cmd):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def send(self, s):
        self.p.stdin.write(s + '\n')
        self.p.stdin.flush()

    def read(self):
        out = []
        while True:
            line = self.p.stdout.readline()
            if line == '':
                raise RuntimeError(f'the program ended: {out}')
            if line.strip() == '' and out:
                break
            if line.strip():
                out.append(line.rstrip())
        assert out[0].startswith('='), out
        return out[0][1:].strip()

    def ask(self, s):
        self.send(s)
        return self.read()


def command(engine, level, seed):
    if engine == 'gnugo':
        return [f'{ENGINES}/gnugo/bin/gnugo', '--mode', 'gtp', '--level', str(level), '--chinese-rules', '--never-resign', '--play-out-aftermath', '--capture-all-dead',
                '--seed', str(seed + 1)]
    over = f'maxVisits={level},numSearchThreads=1,allowResignation=false,ponderingEnabled=false,logToStderr=false,logAllGTPCommunication=false,logDir=katago_logs'
    return [f'{ENGINES}/katago-{engine}/run', 'gtp', '-config', f'{ENGINES}/katago-{engine}/default_gtp.cfg', '-model',
            f'{ENGINES}/nets/kata9x9-b18c384nbt-20231025.bin.gz', '-override-config', over]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--blocks', type=int, required=True)
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--sims', type=int, required=True)
    p.add_argument('--engine', default='gnugo', help='gnugo, eigenavx2 (KataGo on the CPU) or cuda12.8-cudnn9.8.0 (KataGo on the GPU)')
    p.add_argument('--level', type=int, default=10, help='GNU Go level, or KataGo visits')
    p.add_argument('--games', type=int, default=64)
    p.add_argument('--warm', type=int, default=0, help='moves chosen in proportion to the visits; 0 as in the paper: always the most visited move')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--sgf', default='')
    cfg = p.parse_args()
    net, w, n = Net(cfg.blocks, cfg.width), jax.device_put(pickle.load(open(cfg.ckpt, 'rb'))), cfg.games
    t0 = time.time()

    @jax.jit
    def think(w, st, key):
        k1, k2 = jax.random.split(key)
        pi, v, _ = search(net, w, st, k1, cfg.sims, 0.0, 1.5)
        return choose(pi, st.step_count, k2, cfg.warm), v

    step = jax.jit(_step)
    prog = [GTP(command(cfg.engine, cfg.level, cfg.seed * 1000 + g)) for g in range(n)]
    for q in prog:
        for s in ('boardsize 9', 'clear_board', 'komi 7.5') + (() if cfg.engine == 'gnugo' else ('kata-set-rules tromp-taylor', 'kata-set-rule suicide false')):
            q.ask(s)
    net_black = np.arange(n) % 2 == 0
    key = jax.random.key(cfg.seed)
    st = _init(jax.random.split(key, n))
    moves, res, illegal, ply = [[] for _ in range(n)], np.zeros(n), 0, 0
    while not (dead := np.asarray(st.terminated)).all():
        key, k = jax.random.split(key)
        black = ply % 2 == 0
        net_turn = net_black == black
        a = np.array(think(w, st, k)[0])
        other = np.flatnonzero(~net_turn & ~dead)
        for g in other:
            prog[g].send(f'genmove {"b" if black else "w"}')
        legal = np.asarray(st.legal_action_mask)
        for g in other:
            a[g] = action(prog[g].read())
            assert legal[g, a[g]], (g, a[g], moves[g])
        for g in np.flatnonzero(net_turn & ~dead):
            prog[g].send(f'play {"b" if black else "w"} {vertex(int(a[g]))}')
        for g in np.flatnonzero(net_turn & ~dead):
            try:
                prog[g].read()
            except AssertionError:                 # a repeated position that the program forbids: the net loses here too
                illegal += 1
        mover = np.asarray(st.current_player)
        st = step(st, jnp.asarray(a))
        r = np.asarray(st.rewards)[np.arange(n), mover] * np.where(net_turn, 1, -1)
        res = np.where(dead, res, r)
        for g in np.flatnonzero(~dead):
            moves[g].append(int(a[g]))
        ply += 1
    for q in prog:
        q.p.kill()
    if cfg.sgf:
        abc = 'abcdefghi'
        with open(cfg.sgf, 'w') as f:
            for g in range(n):
                body = ''.join(f';{"BW"[i % 2]}[{"" if m == 81 else abc[m % 9] + abc[m // 9]}]' for i, m in enumerate(moves[g]))
                names = ('net', cfg.engine) if net_black[g] else (cfg.engine, 'net')
                f.write(f'(;GM[1]SZ[9]KM[7.5]RU[Tromp-Taylor]PB[{names[0]}]PW[{names[1]}]RE[{"B" if (res[g] > 0) == net_black[g] else "W"}+]{body})\n')
    print(json.dumps(dict(vars(cfg), wins=int((res > 0).sum()), wins_black=int((res[net_black] > 0).sum()), wins_white=int((res[~net_black] > 0).sum()),
                          length=float(np.mean([len(m) for m in moves])), illegal=illegal, different=len({tuple(m) for m in moves}), seconds=round(time.time() - t0))), flush=True)


if __name__ == '__main__':
    main()
