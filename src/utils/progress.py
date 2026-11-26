"""
progress.py - newline-based progress bar for long background runs.

One full line per update (no '\r', no tqdm), flushed immediately, so a log file or a `tail -f` shows completion
and ETA in real time:
  [########............] 24/60 (40.0%) | h2_mobilenetv3_f1_s2 | 1.3m/run | Elapsed: 31m | ETA: 46m

Usage:
    bar = Progress(total=len(todo), already_done=n_resumed)   # runs finished before a resume
    for run in todo:
        ...                                                   # train / evaluate
        bar.step(run_name)                                    # after each run
    # inside training, every 10 epochs:
    epoch_line(run_name, epoch, n_epochs, t_start)
ETA uses only the runs finished in THIS process, so resumed runs do not distort the speed.
"""
import time

FULL, EMPTY = "#", "."   # ASCII, so that any console encoding can print it


def fmt_dur(sec: float) -> str:
    if sec != sec or sec < 0:                                    # NaN / unknown
        return "?"
    m = sec / 60
    if m < 1:
        return f"{sec:.0f}s"
    if m < 60:
        return f"{m:.0f}m" if m >= 10 else f"{m:.1f}m"
    return f"{int(m // 60)}h{int(m % 60):02d}m"


def bar(done: int, total: int, width: int = 20) -> str:
    k = int(round(width * done / max(total, 1)))
    return "[" + FULL * k + EMPTY * (width - k) + "]"


class Progress:
    def __init__(self, total: int, already_done: int = 0, unit: str = "run"):
        self.total, self.done, self.unit = total, already_done, unit
        self.t0, self.n_new = time.time(), 0

    def step(self, label: str = "", n: int = 1) -> str:
        self.done += n
        self.n_new += n
        el = time.time() - self.t0
        per = el / self.n_new
        line = (f"{bar(self.done, self.total)} {self.done}/{self.total} ({100 * self.done / max(self.total, 1):.1f}%)"
                f" | {label} | {fmt_dur(per)}/{self.unit} | Elapsed: {fmt_dur(el)}"
                f" | ETA: {fmt_dur(per * (self.total - self.done))}")
        print(line, flush=True)
        return line


def epoch_line(label: str, epoch: int, n_epochs: int, t_start: float, every: int = 10) -> None:
    """Print one progress line every `every` epochs (and at the last epoch); epoch is 1-based."""
    if epoch % every and epoch != n_epochs:
        return
    el = time.time() - t_start
    print(f"    {bar(epoch, n_epochs)} epoch {epoch}/{n_epochs} ({100 * epoch / n_epochs:.1f}%) | {label}"
          f" | Elapsed: {fmt_dur(el)} | ETA: {fmt_dur(el / epoch * (n_epochs - epoch))}", flush=True)
