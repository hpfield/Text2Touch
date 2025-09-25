import numpy as np

from smg_gym.utils.transforms import euler2mat


rot_mat = euler2mat([0.0, 0.0, 0.0, 0.0, 28.0, 0.0])[:3, :3]
local_contact_force = [0.0, 0.0, 3.0] 

print(np.dot(local_contact_force, rot_mat))