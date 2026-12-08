#!/bin/bash
#SBATCH --time=2-00:00:00
#SBATCH --job-name=EEGContrastive
#SBATCH --account=PAS3624
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:v100-32g:2
#SBATCH --cpus-per-task=10
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

module load miniconda3/24.1.2-py310
conda activate fhvae

cd /users/PAS2301/kumar1109/EEG_Contrastive_Encoding
export OMP_NUM_THREADS=1
# compute nodes may have no internet: pre-download the backbone once on a login node:
#   python -c "from transformers import Wav2Vec2Model as M; M.from_pretrained('facebook/wav2vec2-base')"
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less allocator fragmentation (avoids the time_shift wav2vec2 OOM)

# 2 GPUs x batch 8 = effective batch 32. Rerunning this script resumes from <out_dir>/last.pt
torchrun --standalone --nproc_per_node=2 train/contrastive/train_contrastive.py --config config/Stage1-Contrastive/config_contrastive_joint_subjsplit.yaml

# # AAD accuracy (cosine similarity) of the best checkpoint on held-out subjects
# python eval/contrastive/eval_aad.py --ckpt runs/sparr_5s_3negs_layers3-9/best.pt --split test --out runs/sparr_5s_3negs_layers3-9/aad_test.json
