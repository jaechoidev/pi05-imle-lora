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