#!/bin/bash
#SBATCH --time=1-00:00:00
#SBATCH --job-name=TRACE
#SBATCH --account=PAS3624
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

module load miniconda3/24.1.2-py310
conda activate fhvae
# conda activate m3anet

cd /users/PAS2301/kumar1109/EEG_Contrastive_Encoding
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less allocator fragmentation
# the TSE uses no audio backbone (only the frozen EEG tower from enc_ckpt), so there is nothing to pre-download.
# If the compute node has no internet, log wandb offline and `wandb sync` afterwards:
# export WANDB_MODE=offline

# 2 GPUs x data.batch_size 8 = 16 mixtures per step. Rerunning this script resumes from <train.out_dir>/last.pt
# TRACE, no gate (train.loss sisdr): config/Stage2-TSE/tse_config_nogate.yaml
# TRACE, with the pair gate (train.loss sisdr+pair_adv): config/Stage2-TSE/tse_config_gate.yaml
# NeuroSpex: config/neurospex/config_KUL_eeg_neurospex_2spk_paper.yaml
# M3ANet: config/m3anet/config_KUL_eeg_m3anet.yaml
# the fusion is the free choice, e.g. append model.fusion=linear (linear | film | cross_attn | temporal_film)

torchrun --standalone --nproc_per_node=1 train/tse/train_tse.py --config config/Stage2-TSE/tse_config_gate.yaml

# # override anything from the CLI, e.g. another encoder checkpoint / output dir / learning rate:
# torchrun --standalone --nproc_per_node=2 train/tse/train_tse.py --config config/Stage2-TSE/tse_config_gate.yaml \
#     enc_ckpt=runs/joint_KUL_SPARR_encoder_6/best.pt train.out_dir=./runs/tse_sisdr_2 optim.lr=3e-4 wandb.name=tse_sisdr_2
