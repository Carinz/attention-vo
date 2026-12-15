
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch

torch_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', None)

def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
seed_everything(0)

# paths
in_colab = Path('/content').exists()
project_dir = Path(os.environ.get('VO_PROJECT_DIR', Path(__file__).resolve().parents[1]))
data_dir = Path(os.environ.get('VO_DATA_DIR', '/content/data' if in_colab else './data'))
ckpt_dir = project_dir / 'checkpoints'
results_dir = Path(os.environ.get('VO_RESULTS_DIR', './results'))
for d in (project_dir, data_dir, ckpt_dir, results_dir):
    d.mkdir(parents=True, exist_ok=True)

# image sizes
# datasets are 640x480 so I resize by 0.7 to 448x336 to keep 4:3 ratio that is divisible by ViT patch size (14) then 24x32 grid=768 patches
orig_h, orig_w = 480, 640
img_h, img_w = 336, 448
patch = 14
grid_h, grid_w = img_h // patch, img_w // patch
n_patches = grid_h * grid_w
img_scale = img_w / orig_w
assert abs(img_h / orig_h - img_scale) < 1e-9 and img_h % patch == 0 and img_w % patch == 0

# frame gaps
design_gaps = (1, 2, 3, 4)
train_gaps = tuple(range(2, 11)) # frame gaps used for training and validation (2 to 10)
tum_gap = 10 # fixed from the frame rate (10 frames at 30 fps = 1/3 s)

