#!/bin/bash

# # python gen_stable_grasps.py task=allegro_grasp task.rand_params.augment_epsilon=0.05 task.rand_params.augment_noise=0.01

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../ppo_adapt_helpers" || exit 1

# For isaac_gym objects ------------------------------
# Capsule
# obj_name=capsule
# dim_0=(0.027 0.027 0.027 0.027 0.027 0.029 0.029 0.029 0.029 0.029 0.031 0.031 0.031 0.031 0.031)
# dim_1=(0.001 0.003 0.005 0.007 0.009 0.001 0.003 0.005 0.007 0.009 0.001 0.003 0.005 0.007 0.009)
# END=$((${#dim_0[@]}-1))

# Box
# obj_name=box
# dim_0=(0.045 0.045 0.045 0.045 0.050 0.050 0.050 0.055 0.055 0.060)
# dim_1=(0.045 0.050 0.055 0.060 0.050 0.055 0.060 0.055 0.060 0.060)
# END=$((${#dim_0[@]}-1))

# # randomise gravity init pos, and random disturbances-------------------------------------
# for ((i=0;i<=END;i++)); do
#     python gen_stable_grasps.py task=allegro_grasp \
#     task.env.obj_name=${obj_name} task.env.obj_dim.0=${dim_0[i]} task.env.obj_dim.1=${dim_1[i]} \
#     task.env.max_cached_grasp_size=10000 \
#     task.rand_params.augment=True task.rand_params.augment_epsilon=0.2 task.rand_params.augment_noise=0.1 \
#     task.env.hand_name=allegro_digitac_v2_inw_90_45_90.urdf \
#     task.rand_params.rand_obj_set_name=90_45_90_10k \
#     task.rand_params.rand_forces=True \
#     task.rand_params.rand_obj_init_pos=True \
#     task.rand_params.rand_obj_scale=True \
#     task.rand_params.rand_disturbances=True \
#     task.sim.gravity.0=0.0 task.sim.gravity.1=0.0 task.sim.gravity.2=0.0 \
#     task.env.cached_grasp_name=rand_gravity_pos_inw
# done

# For urdf objects-------------------------------------
obj_list=(icosahedron torus ovaloid)
END=$((${#obj_list[@]}-1))

# randomise gravity init pos, and random disturbances-------------------------------------
for ((i=0;i<=END;i++)); do
    python gen_stable_grasps.py task=allegro_grasp task.env.num_envs=2048 \
    task.env.use_obj_urdf=True task.env.obj_urdf=${obj_list[i]} \
    task.env.max_cached_grasp_size=10000 \
    task.rand_params.augment=True task.rand_params.augment_epsilon=0.2 task.rand_params.augment_noise=0.1 \
    task.env.hand_name=allegro_digitac_v2_inw_90_45_90.urdf \
    task.rand_params.rand_obj_set_name=90_45_90_10k \
    task.rand_params.rand_forces=True \
    task.rand_params.rand_obj_init_pos=True \
    task.rand_params.rand_obj_scale=True \
    task.rand_params.rand_disturbances=True \
    task.sim.gravity.0=0.0 task.sim.gravity.1=0.0 task.sim.gravity.2=0.0 \
    task.env.cached_grasp_name=rand_gravity_pos_inw
done