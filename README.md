### Simple Mamba implementation for hit filtering

#### File structure

- mamba propagate 
    - batches
    - model 
    - train
    - infer

- plot debug
    - hit_miss_correlation
    - plot_rejection_vs_purity
    - plot_purity_vs_efficiency
    - plot_threshold_scan
    - plot_roc

Simplest train/infer with pixi (nohup for training recommended, threshold chosen freely depending on target recall/precision): 
- nohup pixi run python -u mamba_propagate.py train --epochs 120 > train.log 2>&1 &
- pixi run python mamba_propagate.py infer --threshold 0.8
