import os
import numpy as np

control_param_path = 'sim_param_thumb_down'

save_param_dir = os.path.join(
    os.path.dirname(__file__),
    '../saved_control_param',
    control_param_path,
)

p_gains = np.load(os.path.join(save_param_dir, 'best_p_gains.npy'))
d_gains = np.load(os.path.join(save_param_dir, 'best_d_gains.npy'))
link_masses = np.load(os.path.join(save_param_dir, 'best_link_masses.npy'))
link_friction = np.load(os.path.join(save_param_dir, 'best_link_friction.npy'))
link_armature = np.load(os.path.join(save_param_dir, 'best_link_armature.npy'))

print(f'p_gains: {p_gains}')
print(f'd_gains: {d_gains}')
print(f'link_masses: {link_masses}')
print(f'link_friction: {link_friction}')
print(f'link_armature: {link_armature}')

print(f'p_gains: max: {max(p_gains)}, min: {min(p_gains)}')
print(f'd_gains: max: {max(d_gains)}, min: {min(d_gains)}')
print(f'link_masses: max: {max(link_masses)}, min: {min(link_masses)}')
print(f'link_friction: max: {max(link_friction)}, min: {min(link_friction)}')
print(f'link_armature: max: {max(link_armature)}, min: {min(link_armature)}')


# save_file = os.path.join(
#     os.path.dirname(__file__),
#     '../saved_grasps/allegro',
#     f'capsule_straight_45_45_45/grasps_r0025w0001_rand_gravity_pos_inw.npy'
# )
# saved_grasp = np.load(save_file)
# print(saved_grasp.shape)
