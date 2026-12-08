#!/bin/bash
# the notebook checkpoints, evaluated like the final evaluation of train.py (40 fixed val batches, ttt_lr sweep for TTT).
# V0 (TTT-naive) is the SWA-32 transformer with test-time TTT
set -e
NB=$HOME/CODE/lm_playground/models
python eval_checkpoint.py --wandb --name NB_REF_full --arch transformer --checkpoint $NB/TransformerLM.pt
python eval_checkpoint.py --wandb --name NB_SWA32 --arch transformer --window_size 32 --checkpoint $NB/SWATransformerLM.pt
python eval_checkpoint.py --wandb --name NB_V0_naive --arch ttt_e2e --window_size 32 --checkpoint $NB/SWATransformerLM.pt
python eval_checkpoint.py --wandb --name NB_V1_e2e --arch ttt_e2e --window_size 32 --checkpoint $NB/TTTE2ETransformerLM_1mlp.pt
