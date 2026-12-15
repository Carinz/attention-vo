# prepare the data
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['MPLBACKEND'] = 'Agg'

import matplotlib.pyplot as plt

from vo.data import load_tartanair, load_tum
from vo.plots import save_fig, plot_traj_topview

ta_train_trajs, ta_val_trajs, ta_val = load_tartanair()
tum_seqs = load_tum()

# data examples
tr = ta_train_trajs[0]
fig, axs = plt.subplots(2, 3, figsize=(15, 8))
axs[0, 0].imshow(tr.image(0))
axs[0, 0].set_title('TartanAir frame 0')
axs[0, 1].imshow(tr.image(4))
axs[0, 1].set_title('TartanAir frame 4')
plot_traj_topview(axs[0, 2], tr.T_w_c, tr.dir.name)
axs[0, 2].scatter(*tr.T_w_c[0, :2, 3], c='r', s=40, label='pair')
axs[0, 2].legend()
axs[0, 2].set_title('trajectory (top view)')

seq = tum_seqs['fr1_room']
axs[1, 0].imshow(seq.image(0))
axs[1, 0].set_title('TUM fr1_room frame 0')
axs[1, 1].imshow(seq.image(4))
axs[1, 1].set_title('TUM fr1_room frame 4')
plot_traj_topview(axs[1, 2], seq.T_w_c, 'fr1_room')
axs[1, 2].set_title('ground truth (top view)')
for a in axs[:, :2].ravel():
    a.axis('off')

plt.tight_layout()
save_fig('data_examples')
