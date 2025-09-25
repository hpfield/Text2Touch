#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../ppo_adapt_helpers" || exit 1


# Full task
python train.py task=allegro_gaiting test=True headless=False task.env.num_envs=10 \
task.env.obj_name=capsule task.env.success_tolerance=0.025 \
task.rand_params.rand_hand_orn=False \
task.rand_params.rand_obj_dim=True task.rand_params.use_dim_list=True  \
task.rand_params.rand_pivot_axel=none \
task.curriculum.reward_curriculum.active=False \
task.curriculum.gravity_curriculum.active=False \
task.priv_obs=True task.asymmetric_obs=False task.history_obs=True \
train.algo=ProprioAdapt train.ppo.trainable_modules=prioprio_adapt_policy \
train.ppo.priv_info=True train.ppo.proprio_adapt=True \
train.ppo.write_stats=False \
train.network.priv_mlp.units.2=64 \
train.ppo.priv_info_embed_dim=64 \
checkpoint=runs/allegro_gaiting_25-02-24-12-19-06/prioprio_adapt_policy_stage2_nn/best.pth