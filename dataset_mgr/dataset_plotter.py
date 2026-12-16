'''
The below code is a way to visualize the spread of action and joint positions in the dataset!
Just enter the start and last epi idx to visualize the data spread.
Alternately can also set the preprocess flag to see how it modifies the spread

---- v2
'''

import numpy as np
import torch
import matplotlib.pyplot as plt


def _np(x):
    if isinstance(x, (list, tuple)) and len(x) and torch.is_tensor(x[0]):
        x = torch.cat(list(x))  # lists of batches now just work
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _prep(data, t, mask):
    d = _np(data)
    lead = d.shape[:-1]
    if t is None:
        t = np.arange(lead[-1]) if len(lead) > 1 else np.arange(lead[0])
        t = np.broadcast_to(t, lead)
    t = np.broadcast_to(_np(t), lead).reshape(-1)
    d = d.reshape(-1, d.shape[-1])
    keep = np.ones(len(d), bool) if mask is None else _np(mask).reshape(-1).astype(bool)
    return d[keep], t[keep]


def _subsample(d, t, max_points):
    if len(d) > max_points:
        idx = np.random.default_rng(0).choice(len(d), max_points, replace=False)
        return d[idx], t[idx]
    return d, t


def _summary(d, names, title):
    print(f"{title}  N={len(d)}")
    for i, n in enumerate(names):
        print(f"  {n}: mean {d[:, i].mean():.3f}  std {d[:, i].std():.3f}  "
              f"min {d[:, i].min():.3f}  max {d[:, i].max():.3f}")


def plot_spread(data, t=None, mask=None, names=("x", "y"), time_label="time",
                lim=None, cmap="viridis", threed=False, title="", max_points=50_000,
                # --- new, all optional ---
                compare=None, labels=("data", "compare"), t_compare=None, mask_compare=None,
                only_scatter=False, invert_y=True):
    d, t0 = _prep(data, t, mask)

    # ---------- new: time-coloured scatter only (single, or side by side) ----------
    if compare is not None or only_scatter:
        panels = [(d, t0, labels[0])]
        _summary(d, names, f"{title} [{labels[0]}]" if compare is not None else title)
        if compare is not None:
            d2, t2 = _prep(compare, t if t_compare is None else t_compare,
                           mask if mask_compare is None else mask_compare)
            _summary(d2, names, f"{title} [{labels[1]}]")
            if len(d) == len(d2):
                print(f"  mean distance {labels[0]} vs {labels[1]}: {np.linalg.norm(d - d2, axis=1).mean():.3f}")
            panels.append((d2, t2, labels[1]))

        allp = np.concatenate([p[0] for p in panels])
        allt = np.concatenate([p[1] for p in panels])
        vmin, vmax = allt.min(), allt.max()  # one colour scale for all panels
        if lim is not None:
            xl = yl = lim
        else:
            pad = lambda lo, hi: (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
            xl, yl = pad(allp[:, 0].min(), allp[:, 0].max()), pad(allp[:, 1].min(), allp[:, 1].max())

        fig, axs = plt.subplots(1, len(panels), figsize=(6 * len(panels) + 1, 5.5),
                                sharex=True, sharey=True, squeeze=False)
        axs = axs[0]
        for ax, (arr, tt, lab) in zip(axs, panels):
            a, tc = _subsample(arr, tt, max_points)
            sc = ax.scatter(a[:, 0], a[:, 1], c=tc, cmap=cmap, s=6, alpha=0.7, vmin=vmin, vmax=vmax)
            ax.set_title(lab);
            ax.set_xlabel(names[0]);
            ax.set_aspect("equal")
        axs[0].set_ylabel(names[1])
        axs[0].set_xlim(*xl);
        axs[0].set_ylim(*yl)
        if invert_y:
            axs[0].invert_yaxis()  # shared, so it applies to all panels
        fig.colorbar(sc, ax=list(axs), label=time_label, shrink=0.85)
        fig.suptitle(title)
        plt.show()
        return

    # ---------- original behaviour (unchanged) ----------
    _summary(d, names, title)
    ds, ts = _subsample(d, t0, max_points)
    rng = lim if lim is not None else (d.min(), d.max())

    fig, axs = plt.subplots(2, 2, figsize=(11, 9))
    ax_sc, ax_den, ax_hx, ax_hy = axs.ravel()

    sc = ax_sc.scatter(ds[:, 0], ds[:, 1], c=ts, cmap=cmap, s=4, alpha=0.6)
    fig.colorbar(sc, ax=ax_sc, label=time_label)
    ax_sc.set_title("points coloured by time")

    hb = ax_den.hexbin(d[:, 0], d[:, 1], gridsize=50, cmap="magma", mincnt=1,
                       extent=(rng[0], rng[1], rng[0], rng[1]) if lim else None)
    fig.colorbar(hb, ax=ax_den, label="count")
    ax_den.set_title("density")

    for ax in (ax_sc, ax_den):
        ax.set_xlabel(names[0]);
        ax.set_ylabel(names[1]);
        ax.set_aspect("equal")
        if lim: ax.set_xlim(*lim); ax.set_ylim(*lim)
        if invert_y: ax.invert_yaxis()

    for ax, i in ((ax_hx, 0), (ax_hy, 1)):
        ax.hist(d[:, i], bins=60, color=f"C{i}")
        ax.axvline(d[:, i].mean(), color="k", ls="--", label="mean")
        ax.set_title(f"{names[i]} distribution");
        ax.legend()
    plt.suptitle(title);
    plt.tight_layout();
    plt.show()

    if threed:
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(projection="3d")
        p = ax.scatter(ds[:, 0], ds[:, 1], ts, c=ts, cmap=cmap, s=3, alpha=0.5)
        ax.set_xlabel(names[0]);
        ax.set_ylabel(names[1]);
        ax.set_zlabel(time_label)
        fig.colorbar(p, ax=ax, shrink=0.6, label=time_label)
        plt.show()

if __name__ == "__main__":
    from pusht_dataset import CustomPushTDataset
    chunk_sz = 100
    start_epi_idx = 0
    last_epi_idx = 150
    dataset = CustomPushTDataset(chunk_sz=chunk_sz, start_epi_idx=start_epi_idx, last_epi_idx=last_epi_idx, dbg_mode=True,
                                 preprocess=True)
    joint_pos = dataset.get_all_joint_states()
    actions = dataset.get_all_actions()

    # print(joint_pos, actions)
    # TODO (Anshu-man567): Maybe do breaks of time between the episodes...

    plot_spread(joint_pos, time_label="episode progress", title="joint_pos")
    plot_spread(actions, time_label="episode progress", title="actions")

    # start_epi_idx = 151
    # last_epi_idx = 205
    # dataset = CustomPushTDataset(chunk_sz=chunk_sz, start_epi_idx=start_epi_idx, last_epi_idx=last_epi_idx, dbg_mode=True,
    #                              preprocess=True)
    # joint_pos = dataset.get_all_joint_states()
    # actions = dataset.get_all_actions()
    #
    # # print(joint_pos, actions)
    # # TODO (Anshu-man567): Maybe do breaks of time between the episodes...
    #
    # plot_spread(joint_pos, time_label="episode progress", title="joint_pos")
    # plot_spread(actions, time_label="episode progress", title="actions")