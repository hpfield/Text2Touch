#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../ppo_adapt_helpers" || exit 1

# Default on sphere
python train.py task=allegro_gaiting \
task.env.obj_name=sphere task.env.lamda_good_contact=0.5 task.env.success_tolerance=0.025 \
task.env.cached_grasp_name=v2 \
task.priv_obs=True task.history_obs=True \
train.algo=ProprioAdapt \
train.ppo.priv_info=True train.ppo.proprio_adapt=True \
train.ppo.proprio_adapt_stage_3=True \
checkpoint=runs/debug_stage_3/default_sphere_new_model_test/stage2_nn/best.pth \
train.ppo.output_name=debug_stage_3/default_sphere_stage_3_train_batches_set_train

# Random axis and gravity ppo from stage 2 ppo adapt
python train.py task=allegro_gaiting max_iterations=200000000 \
task.env.obj_name=capsule \
task.env.lamda_good_contact=0.0 task.env.success_tolerance=0.025 \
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
checkpoint=runs/obs_tuning_for_stage_2/rand_axis_gravity/tol_0030_rot_40/prioprio_adapt_policy_stage2_nn/best.pth  \
train.ppo.output_name=obs_tuning_for_stage_2/rand_axis_gravity/tol_0030_rot_40

# Random axis and gravity fine tune from stage 3 
python train.py task=allegro_gaiting max_iterations=200000000 \
task.env.obj_name=capsule \
task.env.lamda_good_contact=0.0 task.env.success_tolerance=0.025 \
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
checkpoint=runs/obs_tuning_for_stage_2/rand_axis_gravity/inrease_tol_test/prioprio_adapt_stage3_nn/best.pth  \
train.ppo.output_name=obs_tuning_for_stage_2/rand_axis_gravity/inrease_tol_test/stage_3_finetune_both_modules