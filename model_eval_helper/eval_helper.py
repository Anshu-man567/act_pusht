import os, csv, time, numpy as np, torch, gymnasium as gym, gym_pusht
import matplotlib.pyplot as plt

from dataset_mgr.pusht_dataset import CustomPushTDataset
from model.act_policy import ACTPolicy
from cpkt_helper import load_checkpoint, save_checkpoint

OK_THRESHOLD  = 0.95       # on max reward (reward = coverage / 0.95, so this is coverage >= ~0.90)
COV_THRESHOLD = 0.95       # env's own success line (terminated)

FIELDS = ["set", "idx", "exec_steps", "max_cov", "max_cov_step", "last_cov", "max_reward", "best_step", "ok", "done", "steps"]
CASTS  = dict(idx=int, exec_steps=int, max_cov=float, max_cov_step=int, last_cov=float, max_reward=float,
              best_step=int, ok=lambda s: s == "True", done=lambda s: s == "True", steps=int)
SUMMARY_FIELDS = ["exec_steps", "set", "n_eps", "done_n", "done_rate", "ok_rate", "mean_max_cov", "median_max_cov",
                  "mean_last_cov", "mean_max_reward"]

# ---------------- model + env (loaded once, cached per checkpoint) ----------------
class Setup:
    def __init__(self, ckpt_path, device=None, zarr_dir_path=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")   # pass torch.device("cpu") if GPU busy
        self.policy = ACTPolicy(num_of_dofs=2).to(self.device).eval()
        _, self.ckpt = load_checkpoint(ckpt_path, self.policy, device=self.device)
        self.policy.eval()
        extra = self.ckpt.get("extra") or {}
        assert "stats" in extra, "this checkpoint has no saved stats, so the normalisation can't be reproduced"
        stats = {k: (torch.tensor(v) if isinstance(v, list) else v) for k, v in extra["stats"].items()}
        self.chunk_sz = extra["chunk_sz"]
        self.epoch    = self.ckpt.get("epoch")
        self.run_name = os.path.basename(os.path.dirname(ckpt_path))
        zarr_kw  = {"zarr_dir_path": zarr_dir_path} if zarr_dir_path else {}
        self.ds  = CustomPushTDataset(chunk_sz=self.chunk_sz, start_epi_idx=0, last_epi_idx=0, dbg_mode=False, postprocess=stats, **zarr_kw)
        self.env = gym.make("gym_pusht/PushT-v0", render_mode="rgb_array", obs_type="pixels_agent_pos")
        print("checkpoint epoch:", self.epoch, "| chunk_sz", self.chunk_sz, "| params on", next(self.policy.parameters()).device)

    def out_dir(self, run_past_done=False, max_eps=None, blank_img=False):   # one folder shared by all tests, so runs get reused
        d = (f"rollouts/{self.run_name}/ckpt{self.epoch}" + ("_pastdone" if run_past_done else "") + (f"_n{max_eps}" if max_eps else "")
             + ("_blankimg" if blank_img else ""))                  # own folder, so ablation csv's never mix with normal ones
        os.makedirs(d, exist_ok=True); return d

    def reset_exact(self, state, seed=0):                          # places the block exactly (installed reset misplaces it)
        self.env.reset(seed=seed, options={"reset_to_state": [float(v) for v in state]})
        u = self.env.unwrapped
        u.block.angle = float(state[4])                            # angle first, then position
        u.block.position = (float(state[2]), float(state[3]))
        u.space.reindex_shapes_for_body(u.block)
        hold = np.array([u.agent.position.x, u.agent.position.y], dtype=np.float32)
        obs, *_ = self.env.step(hold)                              # one no-op step so obs is the env's own 96x96 image
        return obs

    def run_episode(self, name, kind, idx, exec_steps, max_steps=300, run_past_done=False, seed=0, blank_img=False):
        """kind 'dataset': idx = dataset episode, started from the demo's first frame (reset_exact).
           kind 'seeds'  : idx = env seed, plain random env.reset(seed=idx).
           blank_img     : ablation, feed an all-zero image to check the policy actually uses the camera."""
        assert exec_steps <= self.chunk_sz, f"EXEC_STEPS {exec_steps} > chunk_sz {self.chunk_sz}"
        ds, env = self.ds, self.env
        if kind == "dataset":
            first = 0 if idx == 0 else int(ds.episode_ends[idx - 1])
            init  = np.asarray(ds.zarr_root["data"]["state"][first], dtype=np.float64)
            obs   = self.reset_exact(init, seed=seed)
        else:
            obs, _ = env.reset(seed=int(idx))
        best, best_k, step, done, term = 0.0, 0, 0, False, False
        max_cov, max_cov_k, last_cov, reached_done = 0.0, 0, 0.0, False
        with torch.no_grad():
            while not done and step < max_steps:
                cam, jp = ds.prep_obs(obs)
                if blank_img:                                                       # zeros after normalisation = flat mean-colour image
                    cam = torch.zeros_like(cam)
                a, _, _ = self.policy.decode(cam_input=cam.to(self.device), joint_pos=jp.to(self.device))
                chunk = ds.to_pixels(a.permute(1, 0, 2)[0]).numpy()                 # [chunk_sz, 2] in pixels
                for k in range(exec_steps):                                         # run several actions, then replan
                    obs, r, term, trunc, info = env.step(chunk[k]); step += 1
                    cov = float(info["coverage"]); last_cov = cov
                    reached_done |= bool(term)
                    if r > best: best, best_k = r, step
                    if cov > max_cov: max_cov, max_cov_k = cov, step
                    if (term and not run_past_done) or trunc or step >= max_steps:
                        done = True; break
        return dict(set=name, idx=idx, exec_steps=exec_steps, max_cov=round(max_cov, 4), max_cov_step=max_cov_k,
                    last_cov=round(last_cov, 4), max_reward=round(float(best), 4), best_step=best_k,
                    ok=bool(best >= OK_THRESHOLD), done=reached_done, steps=step)

_SETUP = {}
def get_setup(ckpt_path, device=None, zarr_dir_path=None):
    if _SETUP.get("path") != ckpt_path:
        if "S" in _SETUP: _SETUP["S"].env.close()
        _SETUP.update(path=ckpt_path, S=Setup(ckpt_path, device, zarr_dir_path))
    return _SETUP["S"]

# ---------------- csv + summary ----------------
def write_rows(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def load_rows(path):
    with open(path) as f:
        return [{k: CASTS.get(k, str)(v) for k, v in r.items()} for r in csv.DictReader(f)]

def summarize(name, exec_steps, rows):
    mc = np.array([r["max_cov"] for r in rows]);  lc = np.array([r["last_cov"] for r in rows])
    mr = np.array([r["max_reward"] for r in rows]); dn = np.array([r["done"] for r in rows]); ok = np.array([r["ok"] for r in rows])
    return dict(exec_steps=exec_steps, set=name, n_eps=len(rows), done_n=int(dn.sum()), done_rate=round(float(dn.mean()), 4),
                ok_rate=round(float(ok.mean()), 4), mean_max_cov=round(float(mc.mean()), 4),
                median_max_cov=round(float(np.median(mc)), 4), mean_last_cov=round(float(lc.mean()), 4),
                mean_max_reward=round(float(mr.mean()), 4))

def print_summary(s, extra=""):
    # DONE = coverage crossed 0.95 (env's success), OK = reward >= 0.95 (reward = coverage / 0.95 capped at 1, so coverage >= ~0.90)
    print(f"EXEC_STEPS {s['exec_steps']:3d} [{s['set']:7s}] n {s['n_eps']:3d} | DONE(cov>{COV_THRESHOLD}) {s['done_n']:3d} ({s['done_rate']*100:3.0f}%) | "
          f"OK(reward>={OK_THRESHOLD}) {s['ok_rate']*100:3.0f}% | max coverage mean {s['mean_max_cov']:.3f} med {s['median_max_cov']:.3f} | "
          f"last coverage mean {s['mean_last_cov']:.3f} | max reward mean {s['mean_max_reward']:.3f} {extra}")

def pick(idxs, max_n=None):                                        # evenly spaced subsample for fast coarse runs
    idxs = list(idxs)
    if max_n is None or len(idxs) <= max_n: return idxs
    return [idxs[i] for i in np.linspace(0, len(idxs) - 1, max_n).round().astype(int)]

# ---------------- one (set, EXEC_STEPS) run: rollout + save + resume ----------------
def evaluate_set(S, name, kind, idxs, exec_steps, out_dir, max_steps=300, run_past_done=False,
                 resume=True, max_eps=None, verbose=False, blank_img=False):
    assert blank_img == out_dir.endswith("_blankimg"), "pass the same blank_img to S.out_dir(...) and evaluate_set(...)"
    ids  = pick(idxs, max_eps)
    path = f"{out_dir}/eval_exec{exec_steps}_{name}_{min(ids)}-{max(ids)}.csv"   # range in the name, so different seed sets never share a file
    old  = f"{out_dir}/eval_exec{exec_steps}_{name}.csv"                       # pre-range naming: adopt it only if it holds exactly these episodes
    if resume and not os.path.exists(path) and os.path.exists(old) and [r["idx"] for r in load_rows(old)] == ids:
        os.rename(old, path)
    t0 = time.time()
    if resume and os.path.exists(path) and [r["idx"] for r in load_rows(path)] == ids:
        rows, src = load_rows(path), "loaded"
    else:
        rows = [S.run_episode(name, kind, i, exec_steps, max_steps, run_past_done, blank_img=blank_img) for i in ids]
        write_rows(path, rows, FIELDS); src = f"| {time.time() - t0:.0f}s"
    print_summary(summarize(name, exec_steps, rows), src)
    if verbose:
        for r in rows:
            print(f"   {name} {r['idx']:4d}  coverage: max {r['max_cov']:.3f} @ step {r['max_cov_step']:3d}, last {r['last_cov']:.3f}  |  "
                  f"reward: max {r['max_reward']:.3f} @ step {r['best_step']:3d}  |  "
                  f"{'OK' if r['ok'] else '  '} {'DONE' if r['done'] else '    '}  steps {r['steps']}")
    return rows

# ---------------- plots ----------------
def plot_bars(results, path, max_labels=60):
    """results: {set name: rows}. One image per set, saved as <path stem>_<set>_<first idx>-<last idx>.png (same naming as the csv's).
       Top: max coverage per episode, in episode order.
       Bottom: the same episodes sorted by max coverage, so you can see how the mean is made up."""
    stem = os.path.splitext(path)[0]
    for name, rows in results.items():
        idx = np.array([r["idx"] for r in rows]); mc = np.array([r["max_cov"] for r in rows])
        n, x = len(rows), np.arange(len(rows))
        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(max(8, 0.12 * n + 3), 6.5), sharey=True)

        # ---- episode order ----
        ax0.bar(x, mc, label="max coverage")
        every = max(1, int(np.ceil(n / max_labels)))                       # thin the labels instead of hiding them
        ax0.set_xticks(x[::every]); ax0.set_xticklabels(idx[::every], rotation=90, fontsize=7)
        ax0.set(title=f"{name}: per episode | mean max coverage {mc.mean():.2f}",
                xlabel="episode / seed", ylabel="coverage", xlim=(-1, n))

        # ---- sorted by max coverage, worst to best ----
        order = np.argsort(mc, kind="stable")
        bars = ax1.bar(x, mc[order], label="max coverage")
        med, mid = np.median(mc), (n - 1) / 2                              # mid = median's position in the sorted order
        for k in {int(np.floor(mid)), int(np.ceil(mid))}:                  # 1 bar for odd n, the 2 middle ones for even n
            bars[k].set_color("orange")
        ax1.axvline(mid, c="orange", ls=":", lw=1)
        ax1.annotate(f"median {med:.2f}", (mid, med), textcoords="offset points", xytext=(-6, 8), ha="right",
                     fontsize=8, color="darkorange", fontweight="bold")
        n_ok = int((mc >= COV_THRESHOLD).sum())
        ax1.axvline(n - n_ok - 0.5, c="gray", ls=":", lw=0.8)              # right of this line = episodes that reach the threshold
        ax1.set_xticks([])
        ax1.set(title=f"{name}: sorted by max coverage | {n_ok}/{n} ({100 * n_ok / n:.0f}%) reach {COV_THRESHOLD}",
                xlabel=f"episodes, worst to best (n={n})", ylabel="coverage", xlim=(-1, n))

        for ax in (ax0, ax1):
            ax.axhline(COV_THRESHOLD, ls="--", c="gray", lw=0.8)
            ax.axhline(mc.mean(), c="red", lw=1, label=f"mean {mc.mean():.2f}")
            ax.set_ylim(0, 1.05)
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=4, frameon=False)   # below the plot, off the bars
        base = stem[:-len(f"_{name}")] if stem.endswith(f"_{name}") else stem   # eval_exec16_random.png -> eval_exec16
        out = f"{base}_{name}_{idx.min()}-{idx.max()}"
        plt.tight_layout(); plt.savefig(f"{out}.png", dpi=120); plt.show()

def plot_sweep(summary, set_names, path):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for name in set_names:
        ss = [s for s in summary if s["set"] == name]
        axs[0].plot([s["exec_steps"] for s in ss], [s["done_rate"] * 100 for s in ss], "o-", label=name)
        axs[1].plot([s["exec_steps"] for s in ss], [s["mean_max_cov"] for s in ss], "o-", label=name)
    axs[0].set(xlabel="EXEC_STEPS", ylabel="DONE rate (%)", xscale="log", title="coverage > 0.95 at any step")
    axs[1].set(xlabel="EXEC_STEPS", ylabel="mean max coverage", xscale="log", title="mean of per-episode max coverage")
    for ax in axs: ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.show()