#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../ppo_adapt_helpers" || exit 1

# Test on full task
python train.py task=allegro_gaiting test=True headless=False task.env.num_envs=5 \
train.ppo.write_stats=False \
task.env.obj_name=capsule task.env.success_tolerance=0.015 task.env.lambda_av_penalty=0.5 \
task.env.lamda_good_contact=0.1 task.env.lamda_bad_contact=0.2 \
task.env.lambda_pose_penalty=0.5 task.env.lambda_torque_penalty=0.05 task.env.lambda_work_penalty=0.1 \
task.rand_params.rand_pivot_axel=full_rand \
task.rand_params.rand_hand_orn=False \
task.curriculum.reward_curriculum.active=True \
task.curriculum.gravity_curriculum.active=True \
task.enabled_obs.bool_tip_contacts=True \
task.enabled_obs.net_tip_contact_force_mags=True \
task.enabled_obs.tip_contact_pose=True \
task.enabled_history_obs.bool_tip_contacts=True \
task.enabled_history_obs.net_tip_contact_force_mags=True \
task.enabled_history_obs.tip_contact_pose=True \
task.priv_obs=True task.history_obs=False \
train.algo=PPO train.ppo.priv_info=True train.ppo.proprio_adapt=False \
checkpoint=runs/allegro_gaitingGPT_02-11-17-38-46/stage1_nn/best.pth \
train.network.priv_mlp.units.2=64 \
train.ppo.priv_info_embed_dim=64 \

# checkpoint=runs/rand_axis_copy/tune_real_5/saved_param_cma_pd_noise/stage1_nn/best.pth
# checkpoint=runs/rand_axis/tune_real_5/real_proprio/stage1_nn/best.pth \


#! Replace
# task.env.obj_name=rand \
# task.rand_params.rand_hand_orn=True \
# task.rand_params.rand_obj_mass=True \
# task.rand_params.rand_obj_dim=True task.rand_params.use_dim_list=True  \
# task.rand_params.rand_obj_com=True \
# task.rand_params.rand_disturbances=True \
# task.rand_params.rand_pivot_axel=full_rand \
# task.env.cached_grasp_name=rand_gravity_pos_inw \
# task.curriculum.reward_curriculum.active=False \
# task.curriculum.gravity_curriculum.active=False \
# task.priv_obs=True \