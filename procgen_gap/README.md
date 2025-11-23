# **Code for "Blindfolded Experts Generalize Better: Insights from Robotic Manipulation and Videogames" - Procgen Maze and Heist**
 This folder is adapted from the official codebase for ["The Generalization Gap in Offline Reinforcement Learning"](https://github.com/facebookresearch/gen_dgrl/tree/main/procgen), by [Ishita Mediratta*](https://github.com/ishitamed19), [Qingfei You*](https://github.com/YhgzXxfz), [Minqi Jiang](https://github.com/minqi), [Roberta Raileanu](https://github.com/rraileanu), to support memory based Behavioral Cloning policies.  


## Installation 

To install the required dependencies, clone the repo and run the following commands:

```bash
git clone https://github.com/EvZissel/blindfolded-experts.git
cd blindfolded-experts/procgen_gap

conda create -n blindfolded-expert python=3.9
conda activate blindfolded-expert

conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.6 -c pytorch -c nvidia
pip install -r requirements.txt

pip install procgen
```

---
# Getting Started
Download the datasets for Maze and Heist from [this folder](https://drive.google.com/drive/folders/1ZtEiAEOdoVXbQVw_zVh_H1U-oChFnfGP) and train the agents as following: 

## Train PPO agent

To train the PPO agents of Maze and Heist we provide the following scripts: 
```
# script invocation `run_train_<game>_<mode>.sh --dataset <path_to_data>
# for example:

# train heist BC expert
run_train_heist_expert.sh --dataset <path_to_data>

# train heist blindfolded-expert
run_train_heist_blindfolded.sh --dataset <path_to_data>

# train maze BC expert
run_train_maze_expert.sh --dataset <path_to_data>

# train maze blindfolded-expert
run_train_maze_blindfolded.sh --dataset <path_to_data>
``` 

Replace the `--dataset` paths with your dataset location.  



## Evaluation
To evaluate a trained agent, replace `offline.train_offline_agent` with `offline.evaluate_offline_agent`.
<!-- 
This code will evaluate the agent on train, validation and test levels and also store the results in a `.csv` file inside the same folder where all the model logs are stored at (i.e. `save_path`) -->

E.g. to evaluate BC on ProcGen Heist environment with expert dataset:
```bash
$ python -m offline.evaluate_offline_agent \
--save_path ./offline/checkpoints_ppo_final \
--resume True \
--seed 89 \
--env_name heist \
--num_levels 323 \
--distribution_mode=easy
--xpid lr-20251005-092115-batch-size-128-hidden-1024-lr-1e-05-seed-89 \
--dataset=/home/data/data_expert_200_seeds_20_traj/ \
--lr=1e-5 \
--batch_size=256 \
--epochs=150 \
--hidden_size=1024 \
--agent_model=pporesnetbase \
--save_path=./offline/checkpoints \
```

To evaluate BC on ProcGen Maze environment with expert dataset:
```bash
$ python -m offline.evaluate_offline_agent \
--resume True \
--seed 89 \
--env_name maze \
--num_levels 318 \
--distribution_mode=easy
--xpid lr-20251005-092115-batch-size-128-hidden-1024-lr-1e-05-seed-89 \
--dataset=/home/data/data_expert_200_seeds_20_traj/ \
--lr=1e-5 \
--batch_size=256 \
--epochs=150 \
--hidden_size=1024 \
--agent_model=pporesnetbase \
--save_path=./offline/checkpoints \
```