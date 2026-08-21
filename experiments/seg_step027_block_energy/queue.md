
## Submitted 2026-08-19T04:03:16.321017+00:00
- reason: Measure joules for the iso-GMAC block family: wall-clock mispricing is two-backend CONFIRMED but energy - the axis the goal names - has never been measured. Tests whether sep is slow-but-cheap (launch-bound, idling SMs) or slow-and-expensive, which reverses its verdict for a battery-powered drone.

## Submitted 2026-08-19T04:09:05.783459+00:00
- reason: Measure joules/iter per block family on CUDA to test whether energy tracks the 3.43x wall-clock gap or decouples (launch-bound sep idling the SMs). Resubmit after PowerSampler _stop/_halt shadowing fix.

## Submitted 2026-08-20T11:12:46.325788+00:00
- reason: seg_step027b t1: close gate 4 (reps=3 -> medians+spreads) and add per-window contention guard (card_state+clocks.sm each window); adjudicate cnx@b1 favourable decoupling.
