# cw_sparse003 — policy tiebreak under determinism

## Hypothesis
At k=13 (10% neurons/batch), selection policy is a WASH once cudnn
nondeterminism is removed. sparse001's "roundrobin > gradnorm" was cudnn
noise (~1pp drift) exceeding sub-1pp policy gaps at n=2; sparse002 (also
nondeterministic) showed all policies within noise. Determinism now ON in
engine — this run tests whether any real >noise gap survives.

## Configs (k=13 fixed, 4 seeds)
FULL(129) · rrobin · random · gnorm · sampgreedy(pool=39)

## Expected outcome
All sparse policies within ~0.3pp of each other, ~−0.5pp vs FULL. Per-seed
F now bit-reproducible per (seed, config).

## Success criteria
- Policies cluster within noise → WASH CONFIRMED → carry SIMPLEST (random)
  forward, stop tuning policy.
- Any policy clears the rest by >0.5pp across 4 seeds → real gap; investigate.

## Reproduce
scp cw_sparse003.py + cdnet_runner.py + sparse_update.py to box work_dir:
  python3 cw_sparse003.py --scene <highway> --steps 1600 --train-n 200 --seeds 4
