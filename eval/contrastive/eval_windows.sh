#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --job-name=EvalWin
#SBATCH --account=PAS3624
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:v100-32g:1
#SBATCH --cpus-per-task=10
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

module load miniconda3/24.1.2-py310
conda activate fhvae
cd /users/PAS2301/kumar1109/EEG_Contrastive_Encoding
export HF_HUB_OFFLINE=1

CKPT=${CKPT:-runs/joint_KUL_SPARR_encoder_5_swap-eeg/epoch_026.pt}
# Same datasets/splits as eval_epoch_026_w5s (config's val_datasets, val+test). Default hop, same as the 5 s run.
# Add --swap-pairs 1 only if the 5 s run used it (its dir has no _swap suffix, so it did not).
for W in 10 20; do
  python misc/eval_checkpoint.py --ckpt "$CKPT" --splits val test --window $W --batch-size 4
done
