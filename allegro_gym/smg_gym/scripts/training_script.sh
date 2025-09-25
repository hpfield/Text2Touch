#!/bin/bash


SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../ppo_adapt_helpers" || exit 1


python train.py task=allegro_gaiting max_iterations=2500000000 \
task.env.obj_name=capsule task.env.success_tolerance=0.015 task.env.lambda_av_penalty=0.5 \
task.env.lamda_good_contact=0.1 task.env.lamda_bad_contact=0.2 \
task.env.lambda_pose_penalty=0.5 task.env.lambda_torque_penalty=0.05 task.env.lambda_work_penalty=0.1 \
task.rand_params.rand_pivot_axel=full_rand \
task.rand_params.rand_hand_orn=True \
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
train.ppo.output_name=rand_axis/tune_real_6/increment_50

python train.py task=allegro_gaiting max_iterations=600000000 \
task.env.obj_name=capsule task.env.lambda_av_penalty=0.5 \
task.env.lamda_good_contact=0.1 task.env.lamda_bad_contact=0.2 \
task.env.lambda_pose_penalty=0.5 task.env.lambda_torque_penalty=0.05 task.env.lambda_work_penalty=0.1 \
task.rand_params.rand_pivot_axel=full_rand \
task.rand_params.rand_hand_orn=True \
task.curriculum.reward_curriculum.active=False \
task.curriculum.gravity_curriculum.active=False \
task.priv_obs=True task.history_obs=True \
train.algo=ProprioAdapt \
train.ppo.priv_info=True train.ppo.proprio_adapt=True train.ppo.trainable_modules=prioprio_adapt_policy \
checkpoint=runs/rand_axis/tune_real_6/increment_50/stage1_nn/best.pth \
train.ppo.output_name=rand_axis/tune_real_6/increment_50/full_touch