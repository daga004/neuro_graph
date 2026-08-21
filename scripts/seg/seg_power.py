"""GPU power probing for energy measurements. nvidia-smi only — no fabricated joules elsewhere.

Split out of seg_step027 so the sampler is reusable and both files stay under the 200-line cap.
"""
from __future__ import annotations
import statistics, subprocess, threading, time


def power_w() -> float | None:
    """Instantaneous board draw in watts, or None if the probe fails."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=power.draw",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def card_state(name: str = "") -> dict:
    """Co-tenancy snapshot. seg_step015's lesson: a power or latency number without card state is
    not evidence — a co-tenant inflates both."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return {"device": "cuda", "name": name, "gpu": q.stdout.strip(),
                "compute_apps": procs.stdout.strip().splitlines()}
    except Exception as e:                                  # probe must never sink the measurement
        return {"device": "cuda", "probe_error": repr(e)}


def idle_watts(seconds: float) -> float:
    """Median baseline draw with nothing dispatched. Subtracted downstream to isolate the
    architecture's own cost: a drone's SoC pays the idle term whichever net it runs, so the
    net-of-idle figure is what actually discriminates architectures."""
    ws = []
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        w = power_w()
        if w is not None:
            ws.append(w)
    return statistics.median(ws) if ws else float("nan")


class PowerSampler(threading.Thread):
    """Polls power.draw off-thread while the measured loop runs on the main thread.

    Integration is trapezoidal over ACTUAL sample timestamps, not an assumed cadence: an nvidia-smi
    call takes tens of ms and jitters, so assuming 1/hz would bias the integral by an unknown amount.
    """

    def __init__(self, hz: float):
        super().__init__(daemon=True)
        self.dt = 1.0 / hz
        self.samples: list[tuple[float, float]] = []
        # NOT `_stop`: threading.Thread already has a private `_stop()` method and
        # shadowing it makes join() raise 'Event object is not callable'.
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            w = power_w()
            if w is not None:
                self.samples.append((time.perf_counter(), w))
            self._halt.wait(self.dt)

    def stop(self) -> tuple[float, float, int]:
        """Returns (joules, mean_watts, n_samples). NaN if too few samples to integrate."""
        self._halt.set()
        if self.is_alive():
            self.join(timeout=5)
        s = self.samples
        if len(s) < 2:
            return float("nan"), float("nan"), len(s)
        j = sum((s[i + 1][0] - s[i][0]) * (s[i + 1][1] + s[i][1]) / 2 for i in range(len(s) - 1))
        span = s[-1][0] - s[0][0]
        return j, (j / span if span > 0 else float("nan")), len(s)


def clocks_sm() -> int | None:
    """Current SM clock in MHz, or None if the probe fails. One query per window settles any
    future 'did the clocks drop mid-run?' question without a separate experiment."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def aggregate_reps(reps: list[dict]) -> dict:
    """Collapse N per-window measurements into medians + min-max spreads + raw per-rep values.
    A condition is `contaminated` if any window saw a non-empty compute_apps list — recorded,
    never used to abort, so the data stays inspectable."""
    keys = ("ms_per_iter", "mean_w", "j_per_iter", "j_per_iter_net")
    agg: dict = {"reps": len(reps), "per_rep": reps}
    for k in keys:
        vals = [r[k] for r in reps]
        agg[k] = round(statistics.median(vals), 6)
        agg[k + "_spread"] = [round(min(vals), 6), round(max(vals), 6)]
    agg["n_power_samples"] = [r["n_power_samples"] for r in reps]
    agg["sm_clock"] = [r.get("sm_clock") for r in reps]
    agg["contaminated"] = any(r.get("compute_apps") for r in reps)
    return agg
