#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../ppo_adapt_helpers" || exit 1



# Training full task for stage 2
python train.py task=allegro_gaiting train=allegro_gaiting_ppo max_iterations=1000000000 \
task.env.success_tolerance=0.025 \
task.env.obj_name=capsule task.env.lambda_av_penalty=0.5 \
task.env.lamda_good_contact=0.1 task.env.lamda_bad_contact=0.2 task.env.lambda_contact_normal_penalty=0.0 task.env.lambda_tip_force_penalty=0.0 \
task.env.lambda_pose_penalty=0.5 task.env.lambda_torque_penalty=0.05 task.env.lambda_work_penalty=0.1 \
task.rand_params.rand_pivot_axel=full_rand \
task.rand_params.rand_hand_orn=True \
task.curriculum.reward_curriculum.active=False \
task.curriculum.gravity_curriculum.active=False \
task.enabled_obs.bool_tip_contacts=True \
task.enabled_obs.net_tip_contact_force_mags=True \
task.enabled_obs.tip_contact_pose=True \
task.enabled_history_obs.bool_tip_contacts=True \
task.enabled_history_obs.net_tip_contact_force_mags=True \
task.enabled_history_obs.tip_contact_pose=True \
task.priv_obs=True task.history_obs=True \
train.algo=ProprioAdapt \
train.ppo.priv_info=True train.ppo.proprio_adapt=True train.ppo.trainable_modules=prioprio_adapt_policy \
checkpoint=runs/allegro_gaitingGPT_12-10-11-48-14/stage1_nn/best.pth \
train.ppo.output_name=rand_axis/tune_real_5/saved_param_thumb_noise/force_pose \
train.network.priv_mlp.units.2=64 \
train.ppo.priv_info_embed_dim=64