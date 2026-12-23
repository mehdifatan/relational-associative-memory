"""Tiny scheduler for the Kaggle notebooks: runs jobs as separate processes on free GPUs, in list order, when their
dependencies are done. A job that finished before (its .done marker exists) is skipped, so re-running the cell resumes.
A job that fails stops only the jobs that depend on it.  Logs: logs/<job>.log"""
import os, time, subprocess


class Job:
    def __init__(self, name, cmd, deps=(), ngpu=1):
        self.name, self.cmd, self.deps, self.ngpu = name, cmd, list(deps), ngpu
    def done(self): return os.path.exists(f"logs/{self.name}.done")


def tail(path, n=1):
    try:
        lines = [l for l in open(path, errors="ignore").read().replace("\r", "\n").split("\n") if l.strip() and "Warning" not in l]
        return " | ".join(lines[-n:])[-220:]
    except FileNotFoundError: return ""


def run(jobs, n_gpu=2, report_every=600):
    os.makedirs("logs", exist_ok=True); free = list(range(n_gpu)); running = {}; failed = set(); t0 = time.time(); last = t0
    finished = {j.name for j in jobs if j.done()}
    if finished: print("already done (skipped):", ", ".join(sorted(finished)), flush=True)
    while True:
        for j in jobs:
            if j.name in finished or j.name in running or j.name in failed: continue
            if any(d in failed for d in j.deps):
                failed.add(j.name); print(f"[skip] {j.name}: a job it needs failed", flush=True); continue
            if not all(d in finished for d in j.deps) or len(free) < j.ngpu: continue
            g = free[:j.ngpu]; free = free[j.ngpu:]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, g)), PYTHONWARNINGS="ignore")
            p = subprocess.Popen(f"{j.cmd} && touch logs/{j.name}.done", shell=True, env=env,
                                 stdout=open(f"logs/{j.name}.log", "w"), stderr=subprocess.STDOUT)
            running[j.name] = (p, g, time.time())
            print(f"[{time.strftime('%H:%M')}] start {j.name} on GPU {g}", flush=True)
        if not running: break
        time.sleep(20)
        for name, (p, g, ts) in list(running.items()):
            if p.poll() is None: continue
            del running[name]; free = sorted(free + g); mins = (time.time() - ts) / 60
            if p.returncode == 0:
                finished.add(name); print(f"[{time.strftime('%H:%M')}] done  {name} ({mins:.0f} min)  {tail(f'logs/{name}.log')}", flush=True)
            else:
                failed.add(name); print(f"[{time.strftime('%H:%M')}] FAILED {name} ({mins:.0f} min), last lines:\n{tail(f'logs/{name}.log', 15)}", flush=True)
        if time.time() - last > report_every:
            last = time.time()
            for name, (p, g, ts) in running.items():
                print(f"   ... {name}: {(time.time() - ts) / 60:.0f} min  {tail(f'logs/{name}.log')}", flush=True)
    print(f"all jobs finished in {(time.time() - t0) / 3600:.1f} h" + (f"; failed: {sorted(failed)}" if failed else ""), flush=True)
