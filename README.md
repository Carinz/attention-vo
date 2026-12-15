# Attention as Correspondence: Indoor Visual Odometry from a Vision Transformer

Final project for COMS4731 Computer Vision, Carina Flaxer

## Overview

The project estimates how a single camera moves between two video frames. Each frame goes through a frozen DINOv2
encoder, and a small attention matcher turns its patch tokens into matches with confidences. A fine CNN refines the
matches, and a weighted eight-point solver (RANSAC at test time) turns them into the camera rotation and direction
of motion. A scale head predicts the length of each step, and loop closure with pose-graph optimization builds the
trajectory. The model is trained on TartanAir (simulation) and tested on TUM RGB-D (real camera) and on a phone video.

## Repository

- `vo/`: the code (data, model, solver, training, evaluation, odometry, SLAM).
- `scripts/`: one script per stage. Each prints its tables and saves its figures to `results/`.
- `run_colab.ipynb`: runs all the stages on Google Colab.

## How to run

1. Clone the repository with `git clone https://github.com/Carinz/attention-vo.git` and install the requirements with
   `pip install -r requirements.txt`.
2. The trained models are in `checkpoints/`, so the evaluation runs without training. The datasets are downloaded
   on the first run. For the demo, put a phone video named `demo_video.mp4` in the repository folder.
3. Run the scripts in `scripts/` in this order: `prepare_data.py`, `design_experiments.py`, `train_matcher.py` (with
   `--run matcher_v1`, `matcher_v2_depth`, `matcher_v3_refine`), `evaluate_tartanair.py`, `train_scale_head.py`,
   `run_tum.py`, `run_video.py`. Training is skipped when a finished checkpoint exists.

On Google Colab, `run_colab.ipynb` runs all the scripts.
