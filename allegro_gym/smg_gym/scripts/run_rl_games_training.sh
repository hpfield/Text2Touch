#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../rl_games_helpers" || exit 1

# Generate some grasps
# python gen_stable_grasps.py task=allegro_grasp task.env.obj_name=box
# python gen_stable_grasps.py task=allegro_grasp task.env.obj_name=capsule

# # rotating without seeing paper 
# 4 with more deviation constraints
python train.py task=allegro_gaiting max_iterations=800 train.params.config.full_experiment_name=allegro/sphere/no_priv_see_rot_7 \
task.env.reach_goal_bonus=0.0 task.env.early_reset_penalty=50 \
task.env.axis_deviat_reset_dist=0.4 \
task.env.lamda_good_contact=0.5 \
task.env.lambda_com_dist=0.0 task.env.lambda_linvel_penalty=0.0 task.env.lambda_axis_cos_dist=10.0 \
task.env.lambda_delta_rot=15.0 task.env.lambda_av=0.1 task.env.lambda_kp=0.0 \
task.env.lambda_pose_penalty=0.0 task.env.lambda_torque_penalty=0.0003 task.env.lambda_work_penalty=0.0003 \

python train.py task=allegro_gaiting max_iterations=800 train.params.config.full_experiment_name=allegro/sphere/no_priv_see_rot_8 \
task.env.reach_goal_bonus=0.0 task.env.early_reset_penalty=50 \
task.env.axis_deviat_reset_dist=0.5 \
task.env.lamda_good_contact=0.5 \
task.env.lambda_com_dist=0.0 task.env.lambda_linvel_penalty=0.0 task.env.lambda_axis_cos_dist=20.0 \
task.env.lambda_delta_rot=15.0 task.env.lambda_av=0.1 task.env.lambda_kp=0.0 \
task.env.lambda_pose_penalty=0.0 task.env.lambda_torque_penalty=0.0003 task.env.lambda_work_penalty=0.0003 \

python train.py task=allegro_gaiting max_iterations=800 train.params.config.full_experiment_name=allegro/sphere/no_priv_see_rot_9 \
task.env.reach_goal_bonus=0.0 task.env.early_reset_penalty=50 \
task.env.axis_deviat_reset_dist=0.5 \
task.env.lamda_good_contact=0.5 \
task.env.lambda_com_dist=0.0 task.env.lambda_linvel_penalty=0.0 task.env.lambda_axis_cos_dist=10.0 \
task.env.lambda_delta_rot=10.0 task.env.lambda_av=0.1 task.env.lambda_kp=0.0 \
task.env.lambda_pose_penalty=0.0 task.env.lambda_torque_penalty=0.0003 task.env.lambda_work_penalty=0.0003 \

# Try 5-6 but good contacts
python train.py task=allegro_gaiting max_iterations=800 train.params.config.full_experiment_name=allegro/sphere/no_priv_see_rot_10 \
task.env.reach_goal_bonus=0.0 task.env.early_reset_penalty=50 \
task.env.axis_deviat_reset_dist=0.5 \
task.env.lamda_good_contact=0.5 task.env.require_contact=True \
task.env.lambda_com_dist=0.0 task.env.lambda_linvel_penalty=0.0 task.env.lambda_axis_cos_dist=10.0 \
task.env.lambda_delta_rot=15.0 task.env.lambda_av=0.1 task.env.lambda_kp=0.0 \
task.env.lambda_pose_penalty=0.0 task.env.lambda_torque_penalty=0.0003 task.env.lambda_work_penalty=0.0003 \

# Some training with different observations
python train.py task=allegro_gaiting max_iterations=800 train.params.config.full_experiment_name=allegro/sphere/no_priv_rot_rew_tune_23 \
task.env.reach_goal_bonus=0.0 task.env.axis_deviat_reset_dist=0.5 task.env.early_reset_penalty=50 \
task.env.lamda_good_contact=0.3 task.env.require_contact=False \
task.env.lambda_com_dist=1.0 task.env.lambda_linvel_penalty=1.0 task.env.lambda_axis_cos_dist=20.0 \
task.env.lambda_delta_rot=10.0 task.env.lambda_av=0.0 task.env.lambda_kp=1.0 \
task.env.lambda_pose_penalty=0.0 task.env.lambda_torque_penalty=0.0 task.env.lambda_work_penalty=0.0 \

python train.py task=allegro_gaiting max_iterations=800 train.params.config.full_experiment_name=allegro/sphere/no_priv_rot_rew_tune_24 \
task.env.reach_goal_bonus=0.0 task.env.axis_deviat_reset_dist=0.5 task.env.early_reset_penalty=50 \
task.env.lamda_good_contact=0.0 task.env.require_contact=True \
task.env.lambda_com_dist=1.0 task.env.lambda_linvel_penalty=1.0 task.env.lambda_axis_cos_dist=20.0 \
task.env.lambda_delta_rot=10.0 task.env.lambda_av=0.0 task.env.lambda_kp=0.0 \
task.env.lambda_pose_penalty=0.3 task.env.lambda_torque_penalty=0.0 task.env.lambda_work_penalty=0.0 \

# Train full task with rl games
python train.py task=allegro_gaiting max_iterations=800000000 train.params.config.full_experiment_name=allegro/full_task/full_with_rnn_1 \
task.env.obj_name=capsule \
task.env.cached_grasp_name=rand_gravity_pos \
task.env.lamda_good_contact=0.3 \
task.rand_params.rand_forces=True \
task.rand_params.rand_obj_mass=True \
task.rand_params.rand_obj_dim=True task.rand_params.use_dim_list=True \
task.rand_params.rand_pivot_axel=full_rand \
task.sim.gravity.0=0.0 task.sim.gravity.1=0.0 task.sim.gravity.2=0.0 \
task.priv_obs=True \
task.enabled_obs.object_forces=True \
task.enabled_obs.object_masses=True \
task.enabled_obs.object_dims=True 