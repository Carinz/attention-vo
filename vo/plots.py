import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from vo.config import results_dir

def save_fig(name):
    path = results_dir / f'{name}.png'
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()

def show_matches(img1, img2, p1, p2, color=None, max_lines=150, title='', name='matches'):
    canvas = np.concatenate([img1, img2], axis=1)
    plt.figure(figsize=(14, 5))
    plt.imshow(canvas)
    plt.axis('off')
    plt.title(title)
    idx = np.random.default_rng(0).permutation(len(p1))[:max_lines]
    for k in idx:
        c = 'lime' if color is None else color[k]
        plt.plot([p1[k, 0], p2[k, 0] + img1.shape[1]], [p1[k, 1], p2[k, 1]], '-', color=c, lw=0.8)
        plt.scatter([p1[k, 0], p2[k, 0] + img1.shape[1]], [p1[k, 1], p2[k, 1]], s=5, color=c)
    save_fig(name)

def plot_traj_topview(ax, T_w_c, label, axes=(0, 1)):
    p = T_w_c[:, :3, 3]
    ax.plot(p[:, axes[0]], p[:, axes[1]], label=label)
    ax.scatter(p[0, axes[0]], p[0, axes[1]], marker='o', c='k', s=15)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
