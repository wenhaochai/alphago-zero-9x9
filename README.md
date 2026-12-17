# Go Deep

A reproduction of AlphaGo Zero (Silver et al., 2017) on a 9x9 board in JAX. The rules of Go and the batch of searches run on the GPU. The main run used [Pgx](https://github.com/sotetsuk/pgx) and [Mctx](https://github.com/google-deepmind/mctx) for them; the code here is a faster version that gives the same games and the same visits in our tests (the version of the main run is in the first commits). The policy head has no ReLU and no learned scale or offset in its BatchNorm, unlike the paper, because with them the head died in some short runs; `agz.Net` still reads nets of the old kind. The results are on the [experiment page](https://wenhaochai.com/exps/agz9.html).

| File | Content |
|---|---|
| `agz.py` | net, search, self-play, training and gate of the main run |
| `run.sh` | the main run: 20 blocks, 256 channels, 400 simulations, 1,000,000 games on 8 H100 |
| `gtp_match.py` | matches against GNU Go or KataGo |
| `go9.py`, `test_go9.py` | the 9x9 rules for a batch of boards, and their test against Pgx |
| `league.py` | matches between nets, Elo ratings |
| `short/train.py` | the same loop with a time limit, the gate beside the self-play, fresh BatchNorm statistics |
| `short/stab.py` | how often the policy head dies at a learning rate and warm-up |
| `short/bn_check.py`, `short/value_check.py` | value error with saved and with recomputed BatchNorm statistics |
| `short/sims_check.py` | two nets at different numbers of simulations |

## Install

```
pip install "jax[cuda12]==0.12.1" flax optax pgx==2.6.0 mctx==0.0.71 scipy
python test_agz.py
```

## Run

```
bash run.sh runs/main
python short/train.py --out runs/6x96 --seconds 900 --blocks 6 --width 96 --sims 100 --boards 16384 --iter_games 5000 --lr 0.05 --bn 16
python gtp_match.py --ckpt runs/main/ckpt/00024.pkl --blocks 20 --width 256 --sims 400 --engine gnugo --level 10 --games 64
```

`gtp_match.py` looks for GNU Go 3.8 and KataGo in `go-engines/`.
