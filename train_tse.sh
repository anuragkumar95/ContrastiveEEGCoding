#!/bin/bash
#SBATCH --time=8:00:00
#SBATCH --job-name=EEGTSE
#SBATCH --account=PAS3624
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=10
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

module load miniconda3/24.1.2-py310
conda activate fhvae

cd /users/PAS2301/kumar1109/EEG_Contrastive_Encoding
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less allocator fragmentation
# the TSE uses no audio backbone (only the frozen EEG tower from enc_ckpt), so there is nothing to pre-download.
# If the compute node has no internet, log wandb offline and `wandb sync` afterwards:
# export WANDB_MODE=offline

# 2 GPUs x data.batch_size 8 = 16 mixtures per step. Rerunning this script resumes from <train.out_dir>/last.pt
# TRACE: config/Stage2-TSE/tse_config_STFT_final2.yaml
# NeuroSpex: config/neurospex/config_KUL_eeg_neurospex_2spk_paper.yaml
torchrun --standalone --nproc_per_node=2 train/tse/train_tse.py --config  config/neurospex/config_KUL_eeg_neurospex_2spk_paper.yaml

# # override anything from the CLI, e.g. another encoder checkpoint / output dir / learning rate:
# torchrun --standalone --nproc_per_node=2 train/tse/train_tse.py --config config/Stage2-TSE/config_tse_2stream.yaml \
#     enc_ckpt=runs/joint_KUL_SPARR_encoder_6/best.pt train.out_dir=./runs/tse_sisdr_2 optim.lr=3e-4 wandb.name=tse_sisdr_2
