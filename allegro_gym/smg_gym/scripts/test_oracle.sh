#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../ppo_adapt_helpers" || exit 1


############# Full task training ################# 
python train.py task=allegro_gaitingGPT train=allegro_gaiting_ppo max_iterations=5000000000 test=True headless=False \
task.env.obj_name=rand task.env.success_tolerance=0.015 task.env.lambda_av_penalty=0.5 \
task.env.lamda_good_contact=0.1 task.env.lamda_bad_contact=0.2 task.env.lambda_contact_normal_penalty=0.0 task.env.lambda_tip_force_penalty=0.0 \
task.env.lambda_pose_penalty=0.5 task.env.lambda_torque_penalty=0.01 task.env.lambda_work_penalty=0.05 \
task.rand_params.rand_pivot_axel=full_rand \
task.curriculum.reward_curriculum.active=True \
task.curriculum.gravity_curriculum.active=False \
task.enabled_obs.bool_tip_contacts=True \
task.enabled_obs.net_tip_contact_force_mags=False \
task.enabled_obs.tip_contact_pose=False \
task.enabled_history_obs.bool_tip_contacts=True \
task.enabled_history_obs.net_tip_contact_force_mags=True \
task.enabled_history_obs.tip_contact_pose=True \
task.priv_obs=True task.history_obs=False \
train.algo=PPO train.ppo.priv_info=True train.ppo.proprio_adapt=False \
num_envs=5 \
train.ppo.minibatch_size=32768 \
checkpoint=runs/allegro_gaitingGPT_10-23-11-20-29/stage1_nn/best.pth
# train.network.priv_mlp.units.2=64 \
# train.ppo.priv_info_embed_dim=64 \


# task.rand_params.rand_pivot_axel=full_rand \
# task.curriculum.gravity_curriculum.active=True \
# task.enabled_obs.bool_tip_contacts=True \
# task.enabled_obs.net_tip_contact_force_mags=False \
# task.enabled_obs.tip_contact_pose=True \
# task.priv_obs=True task.history_obs=False \
# train.algo=PPO train.ppo.priv_info=True train.ppo.proprio_adapt=False \
# train.ppo.output_name=rand_axis/tune_real_5/saved_param_cma_pd_noise \
# num_envs=8192 \
# train.ppo.minibatch_size=32768 \
# task.env.success_tolerance=0.015 \
# train.ppo.use_proprio_hist_teacher=False \
# task.curriculum.gravity_curriculum.active=True

# task.env.obj_name=capsule task.env.success_tolerance=0.015 task.env.lambda_av_penalty=0.5 \
# task.env.lamda_good_contact=0.1 task.env.lamda_bad_contact=0.2 task.env.lambda_contact_normal_penalty=0.0 task.env.lambda_tip_force_penalty=0.0 \
# task.env.lambda_pose_penalty=0.5 task.env.lambda_torque_penalty=0.01 task.env.lambda_work_penalty=0.05 \
# task.rand_params.rand_pivot_axel=full_rand \
# task.curriculum.reward_curriculum.active=False \
# task.curriculum.gravity_curriculum.active=True \
# task.enabled_history_obs.bool_tip_contacts=True \
# task.enabled_history_obs.net_tip_contact_force_mags=True \
# task.enabled_history_obs.tip_contact_pose=True \

# train.network.priv_mlp.units.2=64 \
# train.ppo.priv_info_embed_dim=64 \