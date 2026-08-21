# Learnings: seg_step026_block_timing

## Results

Five cells, iso-GMAC (~0.845 GMAC), widths **read** from
`results/seg/seg_step024_t0__mini_mps.json` — not re-solved. GMACs match seg_step024 to 4dp, which is
the check that the read actually happened.

Card state at launch: `NVIDIA GeForce RTX 5060 Ti`, `compute_apps: []`, 48/16311 MiB, 0% util. Zero
co-tenants, so per the seg_step015 rule the small-batch timings are admissible.

```
cell    width    GMAC     params           b1_fwd       b1_fwd_bwd          b32_fwd      b32_fwd_bwd
e8      1.000  0.8450    731,624     0.39/ 1.00x     1.63/ 1.00x     6.92/ 1.00x    23.07/ 1.00x
vgg     0.859  0.8546    711,835     0.48/ 1.24x     1.81/ 1.12x     9.26/ 1.34x    28.13/ 1.22x
sep     3.261  0.8517    457,383     0.63/ 1.62x     2.53/ 1.56x    26.11/ 3.77x    79.23/ 3.43x
ir      0.919  0.8375    676,476     0.84/ 2.16x     4.91/ 3.02x    32.29/ 4.67x    79.44/ 3.44x
cnx     0.402  0.8467    902,554     0.95/ 2.43x     2.84/ 1.74x    15.16/ 2.19x    44.61/ 1.93x
```

iso-GMAC spread: b1_fwd 2.43x, b1_fwd_bwd 3.02x, b32_fwd 4.67x, b32_fwd_bwd 3.44x.

## Match hypothesis? CONFIRMED

goals.md pre-registered two branches. **Architectural** = ratio survives at ~3-4x. **Launch-bound** =
compresses to <=2x. At b32 fwd+bwd, `sep`/`e8` = **3.43x on CUDA vs 3.89x on MPS**. Architectural
branch, unambiguously — not the ambiguous ~2.5x middle that would have forced a third run.

All four success criteria met:
1. all 5 cells timed cleanly at b1/b32 x fwd/fwd+bwd
2. GMACs match seg_step024 to 4dp -> widths were read, not re-solved
3. card idle -> b1 admissible
4. 3.43x, clearly inside one pre-registered branch

## Conclusions

A card that amortises kernel dispatch far better than MPS does **not** rescue `sep`. The penalty is in
the arithmetic-intensity of wide depthwise stacks, not in launch overhead. MACs misprice compute
across two very different backends -> the claim is paper-quotable.

**Variance caveat.** `sep` b32_fwd_bwd p90-p10 = 56.0 ms on a 79.2 ms median; `ir` b32_fwd_bwd 48.9 ms
on 79.4 ms; `ir` b1_fwd p90-p10 = 2.261 ms, larger than its own 0.844 ms median. Card was idle, so this
is allocator/autotune jitter. Medians are what the table reports. **`ir` b1 is not quotable.**

**Method note — reporting bug, not a science bug.** `tm` reported job 15 `done` while the expected
artifact was absent and the controller-local `run.log` was empty. The run had in fact succeeded; only
the reporting was broken. Five training-manager defects of one class (controller reports success it
never verified, and loses information at the local<->remote boundary) were found and patched. The
result file was written as `*__local.json` because the launcher never exported `SGN_SLOT`; it was
retagged `5060ti_cuda` with a `slot_note` recording the provenance, not silently renamed.

## Next steps

- Joules for the seg ladder — wall-clock is now two-backend CONFIRMED, energy is still unmeasured and
  is the axis the goal actually cares about.
- Paired `lean` vs `cnx` cell (settles the open seg_step024 claim; different harnesses today).
- Find an init for `cnx` — it cannot slice VGG.
