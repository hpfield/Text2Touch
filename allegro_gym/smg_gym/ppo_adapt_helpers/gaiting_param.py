# Joint trajectory folder: action 1 deg 
init_joint_pos = [0.0482,  1.1886,  0.5068, 0.2981,  1.1374,  0.9452,  0.3797, 0.2190,
                -0.0530,  0.9571,  0.3619,  0.2413, -0.0964,  1.2997,  0.3909,  0.3454]

# Joint trajectory 1 folder: action 2 deg with phase shift
# init_joint_pos = [0.0434,  1.0960,  0.4682, 0.2224,  1.2188,  0.9582, 0.3139, 0.1901,
#                 -0.0530,  0.9571,  0.3619,  0.2413, -0.0964,  1.2997,  0.3909,  0.3454]

# init_joint_pos = [0,  0,  0, 0,  0,  0,  0, 0,
#                 0,  0,  0,  0, 0,  0,  0,  0]
init_obj_pos = [-4.1962e-04, -4.0398e-03,  3.7620e-01]
init_ob_orn = [-6.7593e-01,  2.1673e-01,  -7.6445e-02,  7.0022e-01]

# Robot orientation
hand_config = {
    'palm_up': [0.5, -0.5, 0.5, 0.5],
    'palm_down': [-0.5, 0.5, 0.5, 0.5],
    'thumb_up': [0.5, 0.5, 0.5, 0.5], 
    'thumb_down': [-0.5, -0.5, 0.5, 0.5],
    'base_up': [0.7071, 0.7071, 0, 0 ], 
    'base_down': [0, 0, 0.7071, 0.7071],

    'palm_up_rollout': [0.5, -0.5, 0.5, 0.5],
    'palm_down_rollout': [-0.5, 0.5, 0.5, 0.5],
    'thumb_up_rollout': [0.5, 0.5, 0.5, 0.5], 
    'thumb_down_rollout': [-0.5, -0.5, 0.5, 0.5],
    'base_up_rollout': [0.7071, 0.7071, 0, 0 ], 
    'base_down_rollout': [0, 0, 0.7071, 0.7071]
}