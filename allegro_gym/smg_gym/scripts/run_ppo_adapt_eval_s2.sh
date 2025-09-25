#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../ppo_adapt_helpers" || exit 1

# test_objects=(cylinder box icosahedron ellipsoid hexagonal_prism torus ovaloid)
# test_objects=(alarm_clock train elephant rubber_duck stanford_bunny)

# Evaluate full task stage 2: test objects
python train.py task=allegro_gaitingGPT train=allegro_gaitingPPO test=True headless=True task.on_evaluation=True \
task.env.num_envs=4096 \
task.env.fall_reset_dist=1.0 task.env.axis_deviat_reset_dist=3.14 \
task.rand_params.rand_obj_dim=False task.rand_params.use_dim_list=False  \
task.env.use_obj_urdf=True task.rand_params.rand_obj_urdf=True \
task.rand_params.rand_hand_orn=True \
task.rand_params.rand_pivot_axel=full_rand \
task.env.cached_grasp_name=rand_gravity_pos_inw \
task.curriculum.reward_curriculum.active=False \
task.curriculum.gravity_curriculum.active=False \
task.priv_obs=True task.asymmetric_obs=False task.history_obs=True \
train.algo=ProprioAdapt \
train.ppo.priv_info=True train.ppo.proprio_adapt=True train.ppo.trainable_modules=prioprio_adapt_policy \
train.ppo.write_stats=False \
checkpoint=runs/allegro_gaiting_25-02-24-12-19-06/prioprio_adapt_policy_stage2_nn/best.pth \
train.network.priv_mlp.units.2=64 \
train.ppo.priv_info_embed_dim=64 \
