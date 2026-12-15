# tartanair validation

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['MPLBACKEND'] = 'Agg'

from vo.config import ckpt_dir
from vo.data import load_tartanair
from vo.model import load_predictor, predict_dino_baseline
from vo.solver import pose_methods
from vo.evaluation import validation_set, compare_pose_methods

ta_train_trajs, ta_val_trajs, ta_val = load_tartanair()
val_eval_ds, val_eval_loader = validation_set(ta_val_trajs)

predictors = {'frozen DINO argmax': predict_dino_baseline}
for name in ('matcher_v1', 'matcher_v2_depth', 'matcher_v3_refine'):
    if (ckpt_dir / f'{name}.pt').exists():
        predictors[name] = load_predictor(name)

# pose from the matches of the final model with different methods
run_name = 'matcher_v3_refine'
print(run_name)
pose_method_results = compare_pose_methods(predictors[run_name], val_eval_loader)

# fair comparison of all models with and without RANSAC
fair = {}
for name, pred in predictors.items():
    print(f'\n{name}')
    fair[name] = compare_pose_methods(pred, val_eval_loader,
                                      {k: pose_methods[k] for k in ('all, conf weights', 'RANSAC 1px', 'RANSAC 2px')})
