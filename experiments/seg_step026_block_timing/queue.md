
## Submitted 2026-08-17T04:15:23.346287+00:00
- reason: seg_step024's headline claim (MACs misprice iso-GMAC nets by 3.9x wall-clock) rests on mini_mps alone; replicate on CUDA to test whether the spread is kernel-launch overhead (should compress) or architectural (should hold ~4x) before it enters the paper

## Submitted 2026-08-17T16:29:31.870700+00:00
- reason: Replicate seg_step024 iso-GMAC 3.9x wall-clock spread on CUDA; card is idle so b1 numbers are admissible
