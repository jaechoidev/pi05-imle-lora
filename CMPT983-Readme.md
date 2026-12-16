# CMPT 983 Team 2B Codebase
π0.5-IMLE-LoRA: Fast Action Sequence Generation via Implicit Maximum Likelihood Estimation

## Authors
| Name | Email |
|------|-------|
| Zander Mao* | zma40@sfu.ca |
| Jae Choi* | jca589@sfu.ca |


## Policy Variants

### imle branch
Main branch for core IMLE experiments. Used for IMLE, RS-IMLE (Rejection Sampling IMLE), and one-step flow matching experiments comparing different training objectives.

**Available policy variants:**
| Policy | Description | Checkpoint Format |
|--------|-------------|-------------------|
| `pi05_imle` | IMLE head with Action Expert | paligemma.safetensors + action_expert.safetensors |
| `pi05_imle_checkpoint` | IMLE head with Action Expert (for existing checkpoints) | model.safetensors |
| `pi05_imle_lora` | IMLE head with Action Expert + VLM LoRA | model.safetensors (fallback: paligemma + action_expert) |
| `pi05_imle_unet` | IMLE UNet generator (replaces Action Expert) | model.safetensors |

### lora-unet-experiments branch
Experimental branch for UNet architecture variants. Used for ablation studies on different pooling mechanisms and conditioning strategies in the UNet generator.

**Available policy variants:**
| Policy | Description | Checkpoint Format |
|--------|-------------|-------------------|
| `pi05_lora` | Flow matching Action Expert + VLM LoRA | model.safetensors |
| `pi05_lora_imle_ae` | IMLE head with Action Expert + VLM LoRA | model.safetensors |
| `pi05_lora_imle_unet_01` | IMLE UNet generator (mean pooling) + VLM LoRA | model.safetensors |
| `pi05_lora_imle_unet_02` | IMLE UNet generator (attention pooling) + VLM LoRA | model.safetensors |
| `pi05_lora_imle_unet_03` | IMLE UNet generator (attention pooling + type encoding) + VLM LoRA | model.safetensors |


## Setting up in Compute Canada
```bash
module purge

module load StdEnv/2023
module load rust/1.91.0
module load cuda/12.9
module load gcc opencv/4.9.0
module load gcc arrow/21.0.0
module load ffmpeg/7.1.1
module load mujoco/3.3.0
module load gcc/12.3
module load cmake/3.27.7
module load sympy/1.13.3 
module load packaging/25.0 

cd ~/scratch/lerobot
python -m venv lerobot_env
source lerobot_env/bin/activate

# comment out rerun-sdk in the pyproject.toml
pip install -e .

# install transformer
pip install git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi

# install robosuite for evaluation
pip install robosuite==1.4.0
pip install bddl==1.0.1
pip install future==1.0.0
pip install easydict==1.13

```




## Existing checkpoints and dataset

### Pre-trained Base Models
| Model | HuggingFace | Compute Canada Path |
|-------|-------------|---------------------|
| Pi0.5 Libero Finetuned | [lerobot/pi05_libero_finetuned](https://huggingface.co/lerobot/pi05_libero_finetuned) | `/project/aip-keli/jca589/openpi-libero-data/pi05_libero_finetuned/` |
| Pi0.5 Libero Base | [lerobot/pi05_libero_base](https://huggingface.co/lerobot/pi05_libero_base) | `/project/aip-keli/jca589/openpi-libero-data/pi05_libero` |

### Our Fine-tuned Checkpoints (6k steps)
These checkpoints can be downloaded and evaluated in the `IMLE` branch.

| Checkpoint | Google Drive |
|------------|--------------|
| Pi0.5 RS-IMLE | [Pi05_rsimle_6k_finetuned.zip](https://drive.google.com/file/d/18alwfyOtmvQtOiG85mVRmAXs_S9dkfut/view?usp=sharing) |
| Pi0.5 One-Step Flow Matching | [Pi05_one_step_flow_matching_6k_finetuned.zip](https://drive.google.com/file/d/1OqFMuLWXAnqvV46Zmuou-V29U8iY-MPK/view?usp=sharing) |
| Pi0.5 IMLE + LoRA | [Pi05_imle_lora_6k_finetuned.zip](https://drive.google.com/file/d/1x31CGvwbhPlbz5Nxqr8qx8FP0giLpySH/view?usp=sharing) |


These checkpoints can be downloaded and evaluated in the `lora-unet-experiments` branch. [download from google drive folder](https://drive.google.com/drive/folders/10EegZ4XHKtOzIySgHvLMLOqvRe8T-edW?usp=drive_link).

| Checkpoint | Google Drive |
|------------|--------------|
| Pi0.5 LoRA IMLE UNet 01 (mean pooling)-96k| pi05_lora_imle_unet_01.zip |
| Pi0.5 LoRA IMLE UNet 02 (attention pooling)-90k| pi05_lora_imle_unet_02.zip |
| Pi0.5 LoRA IMLE UNet 03 (attention + type encoding)-90k| pi05_lora_imle_unet_03.zip |
| Pi0.5 LoRA IMLE UNet Spatial 01-3k| pi05_lora_imle_unet_spatial_01.zip |
| Pi0.5 LoRA IMLE UNet Spatial 02-3k| pi05_lora_imle_unet_spatial_02.zip |
| Pi0.5 LoRA IMLE UNet Spatial 03-3k | pi05_lora_imle_unet_spatial_03.zip |

### Datasets
| Dataset | HuggingFace | Compute Canada Path |
|---------|-------------|---------------------|
| Libero | [HuggingFaceVLA/libero](https://huggingface.co/datasets/HuggingFaceVLA/libero) | `/project/aip-keli/jca589/openpi-libero-data/.cache/lerobot/HuggingFaceVLA/libero/` |
| Libero Spatial Image v3 | [zak1030/libero_spatial_image_v3](https://huggingface.co/datasets/zak1030/libero_spatial_image_v3) | `/project/aip-keli/jca589/openpi-libero-data/.cache/lerobot/zak1030/libero_spatial_image_v3` |


## Training and Evaluation

### Environment Variables
Compute Canada's default `~/.cache` directory has limited storage. To use larger project disk space, we set some of these environment variables before training/evaluation. Our checkpoints and datasets are stored at `/project/aip-keli/jca589/openpi-libero-data/` and remain available.

- training in compute canada example
```bash
#!/bin/bash

#SBATCH --job-name=pi05_lora_flow
#SBATCH --mem=250G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --time=32:0:0
#SBATCH --mail-user=<jca589@sfu.ca>
#SBATCH --mail-type=ALL
#SBATCH --gres=gpu:l40s:4
#SBATCH --output=logs/strong_reg_%j.out
#SBATCH --error=logs/strong_reg_%j.err

module purge

module load StdEnv/2023
module load rust/1.91.0
module load cuda/12.9
module load gcc opencv/4.9.0
module load gcc arrow/21.0.0
module load ffmpeg/7.1.1
module load mujoco/3.3.0
module load gcc/12.3
module load cmake/3.27.7

cd ~/scratch/lerobot
source lerobot_env/bin/activate

export XLA_CACHE_DIR=/project/aip-keli/jca589/openpi-libero-data/.cache/jax_cache
export OPENPI_DATA_HOME=/project/aip-keli/jca589/openpi-libero-data/.cache/openpi
export HF_HOME=/project/aip-keli/jca589/openpi-libero-data/.cache/huggingface
export TORCH_HOME=/project/aip-keli/jca589/openpi-libero-data/.cache/torch
export WANDB_DIR=/project/aip-keli/jca589/openpi-libero-data/wandb

export HF_LEROBOT_HOME=/project/aip-keli/jca589/openpi-libero-data/.cache/lerobot
export HF_DATASETS_CACHE=/project/aip-keli/jca589/openpi-libero-data/.cache/huggingface/datasets
mkdir -p $HF_HOME $HF_DATASETS_CACHE $HF_LEROBOT_HOME
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export WANDB_DIR=/project/aip-keli/jca589/openpi-libero-data/wandb
export WANDB_CACHE_DIR=/project/aip-keli/jca589/openpi-libero-data/wandb/cache
export WANDB_DATA_DIR=/project/aip-keli/jca589/openpi-libero-data/wandb/data
export WANDB_CONFIG_DIR=/project/aip-keli/jca589/openpi-libero-data/wandb/config
export TMPDIR=/scratch/$USER/tmp

mkdir -p $WANDB_CACHE_DIR
mkdir -p $WANDB_DATA_DIR
mkdir -p $WANDB_CONFIG_DIR
mkdir -p $TMPDIR

PYTHONPATH=/scratch/jca589/LIBERO:$PYTHONPATH

export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl   

# IMPORTANT: Set master address for multi-GPU
export MASTER_ADDR=$(hostname)
export MASTER_PORT=29500

# freeze vlm + imle
TS=$(date +%Y%m%d_%H%M%S)
CUDA_LAUNCH_BLOCKING=1
export PYTHONDONTWRITEBYTECODE=1
accelerate launch --multi_gpu --num_processes=4 \
    src/lerobot/scripts/lerobot_train.py \
    --policy.type=pi05_lora_imle_unet_02 \
    --policy.use_lora=true \
    --policy.pretrained_path=/project/aip-keli/jca589/openpi-libero-data/pi05_libero \
    --dataset.repo_id=HuggingFaceVLA/libero \
    --output_dir=./outputs/pi05_lora_flow_${TS} \
    --batch_size=4 \
    --steps=6000 \
    --policy.scheduler_decay_steps=6000 \
    --save_freq=2000 \
    --eval_freq=6000 \
    --policy.chunk_size=64 \
    --wandb.enable=false \
    --wandb.project=pi05_lora_flow_${TS} \
    --policy.gradient_checkpointing=true \
    --policy.push_to_hub=false \
    --policy.empty_cameras=1 \
    --policy.image_resolution='[224,224]' \
    --policy.normalization_mapping='{"STATE": "MEAN_STD","ACTION": "MEAN_STD","VISUAL": "IDENTITY"}' \
    --rename_map='{"observation.images.image2": "observation.images.wrist_image"}'
```
- Evaluation code
```bash
#!/bin/bash

#SBATCH --job-name=pi05_frozen_imle
#SBATCH --mem=125G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --time=24:0:0
#SBATCH --mail-user=<jca589@sfu.ca>
#SBATCH --mail-type=ALL
#SBATCH --gres=gpu:l40s:2
#SBATCH --output=logs/strong_reg_%j.out
#SBATCH --error=logs/strong_reg_%j.err

module purge

module load StdEnv/2023
module load rust/1.91.0
module load cuda/12.9
module load gcc opencv/4.9.0
module load gcc arrow/21.0.0
module load ffmpeg/7.1.1
module load mujoco/3.3.0
module load gcc/12.3
module load cmake/3.27.7

cd ~/scratch/lerobot
source lerobot_env/bin/activate

export XLA_CACHE_DIR=/project/aip-keli/jca589/openpi-libero-data/.cache/jax_cache
export OPENPI_DATA_HOME=/project/aip-keli/jca589/openpi-libero-data/.cache/openpi
export HF_HOME=/project/aip-keli/jca589/openpi-libero-data/.cache/huggingface
export TORCH_HOME=/project/aip-keli/jca589/openpi-libero-data/.cache/torch
export WANDB_DIR=/project/aip-keli/jca589/openpi-libero-data/wandb

export HF_LEROBOT_HOME=/project/aip-keli/jca589/openpi-libero-data/.cache/lerobot
export HF_DATASETS_CACHE=/project/aip-keli/jca589/openpi-libero-data/.cache/huggingface/datasets
mkdir -p $HF_HOME $HF_DATASETS_CACHE $HF_LEROBOT_HOME
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export WANDB_DIR=/project/aip-keli/jca589/openpi-libero-data/wandb
export WANDB_CACHE_DIR=/project/aip-keli/jca589/openpi-libero-data/wandb/cache
export WANDB_DATA_DIR=/project/aip-keli/jca589/openpi-libero-data/wandb/data
export WANDB_CONFIG_DIR=/project/aip-keli/jca589/openpi-libero-data/wandb/config
export TMPDIR=/scratch/$USER/tmp

mkdir -p $WANDB_CACHE_DIR
mkdir -p $WANDB_DATA_DIR
mkdir -p $WANDB_CONFIG_DIR
mkdir -p $TMPDIR

PYTHONPATH=/scratch/jca589/LIBERO:$PYTHONPATH

export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl   

# IMPORTANT: Set master address for multi-GPU
export MASTER_ADDR=$(hostname)
export MASTER_PORT=29500

# freeze vlm + imle
TS=$(date +%Y%m%d_%H%M%S)
export PYTHONDONTWRITEBYTECODE=1
TORCH_COMPILE_DISABLE=1
lerobot-eval \
    --env.type=libero \
    --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
    --eval.batch_size=1 \
    --eval.n_episodes=10 \
    --policy.path=/home/jca589/scratch/lerobot/outputs/pi05_lora_imle_unet_spatial_20251203_180813/checkpoints/003000/pretrained_model \
    --output_dir=./eval_logs/pi05_lora_imle_unet_spatial_20251203_180813-003000 \
    --policy.compile_model=false \
    --policy.device=cuda \
    --env.max_parallel_tasks=1 
```
