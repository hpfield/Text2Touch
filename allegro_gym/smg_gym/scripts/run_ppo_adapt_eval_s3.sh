#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../ppo_adapt_helpers" || exit 1

# Default for sphere
python train.py task=allegro_gaiting test=True headless=True task.on_evaluation=True \
task.env.num_envs=8192 \
task.priv_obs=True task.history_obs=True \
task.env.obj_name=sphere \
task.env.cached_grasp_name=v2 \
train.algo=ProprioAdapt \
train.ppo.priv_info=True train.ppo.proprio_adapt=True \
train.ppo.write_stats=False \
checkpoint=runs/debug_stage_3/default_sphere_stage_3_beta_schedule/stage3_nn/best.pth

# Capsule rand axis and gravity
python train.py task=allegro_gaiting test=True headless=True task.on_evaluation=True \
task.env.num_envs=8192 \
task.env.obj_name=capsule \
task.rand_params.rand_forces=True \
task.rand_params.rand_obj_mass=False \
task.rand_params.rand_obj_dim=False task.rand_params.use_dim_list=False \
task.rand_params.rand_pivot_axel=full_rand \
task.rand_params.rand_pivot_axel_limit=0.0 \
task.env.cached_grasp_name=rand_gravity_pos \
task.sim.gravity.0=0.0 task.sim.gravity.1=0.0 task.sim.gravity.2=0.0 \
task.priv_obs=True task.asymmetric_obs=False task.history_obs=True \
train.algo=PPO \
train.ppo.priv_info=True train.ppo.proprio_adapt=True train.ppo.trainable_modules=prioprio_adapt \
train.ppo.write_stats=False \
checkpoint=runs/obs_tuning_for_stage_2/stage_tuning/all_stages_test/prioprio_adapt_stage3_nn/best.pth 