#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../ppo_adapt_helpers" || exit 1


python train.py task=allegro_gaiting train=allegro_gaiting_ppo test=True headless=True task.on_evaluation=True \
task.env.num_envs=8192 \
task.env.obj_name=capsule task.env.success_tolerance=0.015 task.env.lambda_av_penalty=0.5 \
task.env.lamda_good_contact=0.1 task.env.lamda_bad_contact=0.2 task.env.lambda_contact_normal_penalty=0.0 task.env.lambda_tip_force_penalty=0.0 \
task.env.lambda_pose_penalty=0.5 task.env.lambda_torque_penalty=0.05 task.env.lambda_work_penalty=0.1 \
task.rand_params.rand_hand_orn=True \
task.rand_params.rand_obj_mass=True \
task.rand_params.rand_obj_dim=True task.rand_params.use_dim_list=True  \
task.rand_params.rand_obj_com=True \
task.rand_params.rand_disturbances=True \
task.rand_params.rand_pivot_axel=full_rand \
task.env.cached_grasp_name=rand_gravity_pos_inw \
task.curriculum.reward_curriculum.active=False \
task.curriculum.gravity_curriculum.active=False \
task.enabled_obs.bool_tip_contacts=True \
task.enabled_obs.net_tip_contact_force_mags=True \
task.enabled_obs.tip_contact_pose=True \
task.enabled_history_obs.bool_tip_contacts=True \
task.enabled_history_obs.net_tip_contact_force_mags=True \
task.enabled_history_obs.tip_contact_pose=True \
task.priv_obs=True \
train.algo=PPO train.ppo.priv_info=True \
train.ppo.write_stats=False \
checkpoint=runs/allegro_gaitingGPT_25-03-29-13-37-32/stage1_nn/best.pth \
train.network.priv_mlp.units.2=64 \
train.ppo.priv_info_embed_dim=64 \
# task.rand_params.gravity_force_scale=0.45 

#! What I had been using for gpt eval
# Evalutate stage 1 full task
# python train.py task=allegro_gaiting train=allegro_gaiting_ppo test=True headless=True task.on_evaluation=True \
# task.env.num_envs=8192 \
# train.ppo.minibatch_size=32768 \
# train.algo=PPO train.ppo.priv_info=True \
# train.ppo.write_stats=False \
# checkpoint=runs/rand_axis_copy/tune_real_5/saved_param_cma_pd_noise/stage1_nn/best.pth  \


# train.network.priv_mlp.units.2=64 \
# train.ppo.priv_info_embed_dim=64 \
# task.enabled_obs.net_tip_contact_force_mags=False \
# task.rand_params.force_obj_mass_scale=0.45

#! Red changes are different in cfg for 30 successes, replace these for future tests.
# task.env.obj_name=capsule task.env.success_tolerance=0.015 \
# task.rand_params.rand_hand_orn=False \ #! True 
# task.rand_params.rand_obj_mass=True \ 
# task.rand_params.rand_obj_dim=True task.rand_params.use_dim_list=True  \
# task.rand_params.rand_obj_com=True \
# task.rand_params.rand_disturbances=True \
# task.rand_params.rand_pivot_axel=full_rand \ #! none
# task.env.cached_grasp_name=rand_gravity_pos_inw \
# task.curriculum.reward_curriculum.active=False \
# task.curriculum.gravity_curriculum.active=False \
# task.priv_obs=True \