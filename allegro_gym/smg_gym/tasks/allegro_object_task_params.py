import enum
from types import SimpleNamespace
import numpy as np


class AllegroObjectTaskDimensions(enum.Enum):

    # cartesian position + quaternion orientation
    PosDim = 3
    OrnDim = 4
    ContactPoseDim = 2
    ContactPoseBinDim = 8
    PoseDim = PosDim + OrnDim

    # linear velocity + angular velcoity
    LinearVelocityDim = 3
    AngularVelocityDim = 3
    VelocityDim = LinearVelocityDim + AngularVelocityDim

    # state: pose + velocity
    StateDim = 13

    # force + torque
    ForceDim = 3
    TorqueDim = 3
    WrenchDim = ForceDim + TorqueDim

    # number of fingers
    NumFingers = 4
    NumUniqueFinger = 2
    FingertipPosDim = PosDim * NumFingers
    FingertipOrnDim = OrnDim * NumFingers
    FingerContactForceDim = ForceDim * NumFingers
    FingerContactTorqueDim = TorqueDim * NumFingers
    FingerContactPoseDim = ContactPoseDim * NumFingers
    FingerContactPoseBinDim = ContactPoseBinDim * NumFingers

    # for three fingers
    NumJointsPerFinger = 4
    ActionDim = NumJointsPerFinger * NumFingers
    NumUniqueJoint = NumJointsPerFinger * NumUniqueFinger
    JointPositionDim = NumJointsPerFinger * NumFingers
    JointVelocityDim = NumJointsPerFinger * NumFingers
    JointTorqueDim = NumJointsPerFinger * NumFingers

    # for object
    NumKeypoints = 6
    KeypointPosDim = PosDim * NumKeypoints
    MassDim = 1
    ObjDimDim = 2
    ObjScaleDim = 1

    # for target
    VecDim = 3


dims = AllegroObjectTaskDimensions

object_properties = {
    "sphere": {
        "radius": 0.035,
        "radius_llim": 0.03,
        "radius_ulim": 0.04,
    },
    "box": {
        "size": [0.055, 0.055],
        "size_llims": [0.055, 0.055],
        "size_ulims": [0.065, 0.065],
    },
    "capsule": {
        "radius": 0.030,
        "radius_llim": 0.03,
        "radius_ulim": 0.034,
        "width": 0.006,
        "width_llim": 0.005,
        "width_ulim": 0.01,
    },
    "pen": {
        "radius": 0.01,
        "radius_llim": 0.005,
        "radius_ulim": 0.015,
        "width": 0.065,
        "width_llim": 0.05,
        "width_ulim": 0.08,
    },
    
    # Some object randomising properties
    "object_pos_init": SimpleNamespace(
        # Old set with bent fingers
        # default=np.array([0.0, -0.0025, 0.37], dtype=np.float32),
        # rand_llim=np.array([0.0, -0.0, 0.36], dtype=np.float32),
        # rand_ulim=np.array([0.0, -0.005, 0.38], dtype=np.float32),
        # New set with straighter fingers
        # default=np.array([0.0, -0.0, 0.38], dtype=np.float32),
        # rand_llim=np.array([0.0, -0.0, 0.37], dtype=np.float32),
        # rand_ulim=np.array([0.0, -0.0, 0.39], dtype=np.float32),
        # In the hand frame
        default=np.array([0.13, -0.0, 0.0], dtype=np.float32),
        rand_llim=np.array([0.12, -0.0, 0.0], dtype=np.float32),
        rand_ulim=np.array([0.14, -0.0, 0.0], dtype=np.float32),
    ),

    "object_mass": SimpleNamespace(
        default=0.05,
        # normal weight
        rand_llim=0.025, #! Uncomment when not doing OOD mass
        rand_ulim=0.2,
        # heavy weight
        # rand_llim=0.05,
        # rand_ulim=0.3,
    ),

    "object_com": SimpleNamespace(
        default=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        rand_llim=np.array([-0.01, -0.01, -0.01], dtype=np.float32),
        rand_ulim=np.array([0.01, 0.01, 0.01], dtype=np.float32),
    ),

    "object_scale": SimpleNamespace(
        default=1.0,
        rand_llim=0.8,
        rand_ulim=1.2,
    )
}

robot_dof_properties = {
    "robot_orn_init": [0.5, -0.5, 0.5, 0.5],                    # Palm up
    # "robot_orn_init": [-0.5, 0.5, 0.5, 0.5],                  # Palm down
    # "robot_orn_init": [0.7071, 0.7071, 0, 0 ],                # base up
    # "robot_orn_init": [0, 0, 0.7071, 0.7071],                 # base down    
    # "robot_orn_init": [0.5, 0.5, 0.5, 0.5],                   # Palm side thumb up/PALM LEFT
    # "robot_orn_init": [-0.5, -0.5, 0.5, 0.5 ],                 # Palm side thumb down/PALM_RIGHT
    # "max_position_delta_rad": np.deg2rad(2.0),
    # "max_position_delta_rad": np.deg2rad(1.5),
    "max_position_delta_rad": np.deg2rad(1.0), #! Needs to match actions scale (acount for deg2rad)
    "max_velocity_radps": np.deg2rad(45.0),
    "max_torque_Nm": 0.5,
    # Depending on sim pd control or custom pd control, the scale for friction and armature can vary
    # sim pd control require much larger friction armature for effective changes
    "friction": [0.01, 0.01, 0.01, 0.01] * dims.NumFingers.value,
    "armature": [0.001, 0.001, 0.001, 0.001] * dims.NumFingers.value,
    "masses": [0.1, 0.1, 0.1, 0.1] * dims.NumFingers.value,
    # "masses": [0.5, 0.5, 0.5, 0.5, 
    #            0.5, 0.5, 0.5, 0.5,
    #            0.5, 0.5, 0.5, 0.5,
    #            0.5, 0.5, 0.5, 0.5,],
}

# The kp and kd gains of the PD control of the fingers.
robot_dof_gains = {
    "p_gains": [3.0] * dims.ActionDim.value,
    "d_gains": [0.1] * dims.ActionDim.value,
}

# robot dof optimization properties
robot_dof_range = {
    # For optimizing unique fingers
    "p_gains": {
        "lower": [1.0] * dims.NumUniqueJoint.value,
        "upper": [6.0] * dims.NumUniqueJoint.value,
    },
    "d_gains": {
        "lower": [0.01] * dims.NumUniqueJoint.value,
        "upper": [1.0] * dims.NumUniqueJoint.value,
    },
    "friction": {
        "lower": [0.0] * dims.NumUniqueJoint.value,
        "upper": [0.1] * dims.NumUniqueJoint.value,
    },
    "armature": {
        "lower": [0.0] * dims.NumUniqueJoint.value,
        "upper": [0.01] * dims.NumUniqueJoint.value, 
    },
    "mass": {
        "lower": [0.0] * dims.NumUniqueJoint.value,
        "upper": [0.2] * dims.NumUniqueJoint.value,
    }

    # # For optimizing fingers together
    # "p_gains": {
    #     "lower": [1.0] * dims.ActionDim.value,
    #     "upper": [5.0] * dims.ActionDim.value,
    # },
    # "d_gains": {
    #     "lower": [0.01] * dims.ActionDim.value,
    #     "upper": [0.5] * dims.ActionDim.value,
    # },
    # "friction": {
    #     "lower": [0.0] * dims.ActionDim.value,
    #     "upper": [0.1] * dims.ActionDim.value,
    # },
    # "armature": {
    #     "lower": [0.0] * dims.ActionDim.value,
    #     "upper": [0.01] * dims.ActionDim.value, 
    # },
    # "mass": {
    #     "lower": [0.0] * dims.ActionDim.value,
    #     "upper": [0.25] * dims.ActionDim.value,
    # }
}

# actuated joints on the hand
# For allegro hand hora
control_joint_names = [
    "joint_0.0", "joint_1.0", "joint_2.0", "joint_3.0",         # Index 
    "joint_12.0", "joint_13.0", "joint_14.0", "joint_15.0",     # Thumb
    "joint_4.0", "joint_5.0", "joint_6.0", "joint_7.0",         # Middle 
    "joint_8.0", "joint_9.0", "joint_10.0", "joint_11.0",       # Pinky
]


# limits of the robot (mapped later: str -> torch.tensor)
robot_limits = {
    "joint_pos": SimpleNamespace(
        # matches those on the real robot
        low=np.array([-0.47, -0.196, -0.174, -0.227, 
                      0.263, -0.105, -0.189, -0.162,
                      -0.47, -0.196, -0.174, -0.227, 
                      -0.47, -0.196, -0.174, -0.227], dtype=np.float32),
        high=np.array([0.47, 1.61, 1.709, 1.618,
                      1.396, 1.163, 1.644, 1.719,
                      0.47, 1.61, 1.709, 1.618,
                      0.47, 1.61, 1.709, 1.618], dtype=np.float32),
        # default=np.array([0.0,  0.0,  0.0,  0.0, 
        #                 0.0,  0.0,  0.0,  0.0, 
        #                 0.0,  0.0,  0.0,  0.0,   
        #                 0.0,  0.0,  0.0,  0.0], dtype=np.float32),
        # Fingers are lower and bent
        # bent pinky 90 thumb 45 index 90
        # default=np.array([0.0819,  1.4016,  0.4886, 0.0214,  
        #                   1.3118,  1.0167,  0.2951, 0.4216,
        #                   0.0096,  0.9200,  0.4585, 0.2130, 
        #                   -0.0723, 1.3275,  0.4897, 0.1732], dtype=np.float32),
        # fingers are a bit higher and straighter
        # Straight pinky 90 degrees
        # default=np.array([-0.0048,  1.3368,  0.3619, 0.0521,  
        #             1.2188,  0.9636,  0.3700, 0.2364,
        #             -0.0145,  1.0867,  0.2847,  0.1278, 
        #             -0.0482,  1.4850,  0.2364,  0.2697], dtype=np.float32),
        # Straight pinky 90 thumb 45 index 90
        default=np.array([0.0578,  1.3368,  0.4102, 0.0521,  
                    1.2420,  0.9322,  0.3797, 0.3927,
                    -0.0000,  1.0312,  0.3136,  0.1278, 
                    -0.0337,  1.4387,  0.2364,  0.2697], dtype=np.float32),
        # Straight pinky 45 thumb 45 index 45
        # default=np.array([-0.0096,  1.2349,  0.4102, 0.0521,  
        #             1.2614,  1.1155,  0.3438, 0.3746,
        #             -0.0000,  1.0312,  0.3136,  0.1278, 
        #             -0.0096,  1.2812,  0.2386,  0.2773], dtype=np.float32),
        # Large limits
        rand_lolim=np.array([-0.3, 0.5, 0.3, -0.227,
                             0.7, 0.4, 0.5, -0.162,
                             -0.2, 0.5, 0.3, -0.227,
                             -0.1, 0.5, 0.3, -0.227], dtype=np.float32),
        rand_uplim=np.array([0.1, 1.5, 1.2, 0.75, 
                             1.396, 1.163, 1.5, 0.7,
                             0.2, 1.5, 1.2, 0.75,
                             0.3, 1.5, 1.2, 0.75] , dtype=np.float32),
    ),
    "joint_vel": SimpleNamespace(
        low=np.full(dims.JointVelocityDim.value, -robot_dof_properties["max_velocity_radps"], dtype=np.float32),
        high=np.full(dims.JointVelocityDim.value, robot_dof_properties["max_velocity_radps"], dtype=np.float32),
        default=np.zeros(dims.JointVelocityDim.value, dtype=np.float32),
    ),
    "joint_eff": SimpleNamespace(
        low=np.full(dims.JointTorqueDim.value, -robot_dof_properties["max_torque_Nm"], dtype=np.float32),
        high=np.full(dims.JointTorqueDim.value, robot_dof_properties["max_torque_Nm"], dtype=np.float32),
        default=np.zeros(dims.JointTorqueDim.value, dtype=np.float32),
    ),
    "fingertip_pos": SimpleNamespace(
        low=np.array([-0.25, -0.25, -0.25] * dims.NumFingers.value, dtype=np.float32),
        high=np.array([0.25, 0.25, 0.25] * dims.NumFingers.value, dtype=np.float32),
    ),
    "fingertip_orn": SimpleNamespace(
        low=-np.ones(4 * dims.NumFingers.value, dtype=np.float32),
        high=np.ones(4 * dims.NumFingers.value, dtype=np.float32),
    ),
    "fingertip_vel": SimpleNamespace(
        low=np.full(dims.VelocityDim.value, -0.25, dtype=np.float32),
        high=np.full(dims.VelocityDim.value, 0.25, dtype=np.float32),
    ),
    "latest_action": SimpleNamespace(
        low=np.full(dims.JointPositionDim.value, -robot_dof_properties["max_position_delta_rad"], dtype=np.float32),
        high=np.full(dims.JointPositionDim.value, robot_dof_properties["max_position_delta_rad"], dtype=np.float32),
    ),
    "prev_action": SimpleNamespace(
        low=np.full(dims.JointPositionDim.value, -robot_dof_properties["max_position_delta_rad"], dtype=np.float32),
        high=np.full(dims.JointPositionDim.value, robot_dof_properties["max_position_delta_rad"], dtype=np.float32),
    ),
    "target_joint_pos": SimpleNamespace(
        low=np.array([-0.47, -0.196, -0.174, -0.227, 
                      0.263, -0.105, -0.189, -0.162,
                      -0.47, -0.196, -0.174, -0.227, 
                      -0.47, -0.196, -0.174, -0.227], dtype=np.float32),
        high=np.array([0.47, 1.61, 1.709, 1.618,
                      1.396, 1.163, 1.644, 1.719,
                      0.47, 1.61, 1.709, 1.618,
                      0.47, 1.61, 1.709, 1.618], dtype=np.float32),
    ),
    "hand_orn": SimpleNamespace(
        low=-np.ones(dims.OrnDim.value, dtype=np.float32),
        high=np.ones(dims.OrnDim.value, dtype=np.float32),
    ),
    "bool_tip_contacts": SimpleNamespace(
        low=np.zeros(dims.NumFingers.value, dtype=np.float32),
        high=np.ones(dims.NumFingers.value, dtype=np.float32),
    ),
    "net_tip_contact_forces": SimpleNamespace(
        low=np.array([-1.0, -1.0, -1.0] * dims.NumFingers.value, dtype=np.float32),
        high=np.array([1.0, 1.0, 1.0] * dims.NumFingers.value, dtype=np.float32),
    ),
    "net_tip_contact_force_mags": SimpleNamespace(
        low=np.array([0.0] * dims.NumFingers.value, dtype=np.float32),
        high=np.array([5.0] * dims.NumFingers.value, dtype=np.float32),
    ),
    "ft_sensor_contact_forces": SimpleNamespace(
        low=np.array([-1.0, -1.0, -1.0] * dims.NumFingers.value, dtype=np.float32),
        high=np.array([1.0, 1.0, 1.0] * dims.NumFingers.value, dtype=np.float32),
    ),
    "ft_sensor_contact_torques": SimpleNamespace(
        low=np.array([-1.0, -1.0, -1.0] * dims.NumFingers.value, dtype=np.float32),
        high=np.array([1.0, 1.0, 1.0] * dims.NumFingers.value, dtype=np.float32),
    ),
    "tip_contact_positions": SimpleNamespace(
        low=np.array([-0.02, -0.02, -0.02] * dims.NumFingers.value, dtype=np.float32),
        high=np.array([0.02, 0.02, 0.02] * dims.NumFingers.value, dtype=np.float32),
    ),
    "tip_contact_normals": SimpleNamespace(
        low=np.array([-1.0, -1.0, -1.0] * dims.NumFingers.value, dtype=np.float32),
        high=np.array([1.0, 1.0, 1.0] * dims.NumFingers.value, dtype=np.float32),
    ),
    "tip_contact_force_mags": SimpleNamespace(
        low=np.array([0.0] * dims.NumFingers.value, dtype=np.float32),
        high=np.array([5.0] * dims.NumFingers.value, dtype=np.float32),
    ),
    "tip_contact_pose": SimpleNamespace(
        low=np.array([-np.deg2rad(30)] * dims.FingerContactPoseDim.value, dtype=np.float32),
        high=np.array([np.deg2rad(30)] * dims.FingerContactPoseDim.value, dtype=np.float32),
    ),
    "tip_contact_pose_low_dim": SimpleNamespace(
        low=np.array([-1.0] * dims.FingerContactPoseDim.value, dtype=np.float32),
        high=np.array([1.0] * dims.FingerContactPoseDim.value, dtype=np.float32),
    ),
    "tip_contact_pose_bins": SimpleNamespace(
        low=np.array([0.0] * dims.FingerContactPoseBinDim.value, dtype=np.float32),
        high=np.array([1.0] * dims.FingerContactPoseBinDim.value, dtype=np.float32),
    ),
    "tip_contact_history": SimpleNamespace(
        low=np.zeros(dims.NumFingers.value, dtype=np.float32),
        high=np.full(dims.NumFingers.value, 100, dtype=np.float32),
    ),
}

object_limits = {
    "object_pos": SimpleNamespace(
        low=np.array([-0.2, -0.2, 0.0], dtype=np.float32),
        high=np.array([0.2, 0.2, 0.4], dtype=np.float32),
    ),
    "object_orn": SimpleNamespace(
        low=-np.ones(4, dtype=np.float32),
        high=np.ones(4, dtype=np.float32),
    ),
    "object_kps": SimpleNamespace(
        low=np.array([-0.3, -0.3, 0.0] * dims.NumKeypoints.value, dtype=np.float32),
        high=np.array([0.3, 0.3, 0.5] * dims.NumKeypoints.value, dtype=np.float32),
    ),
    "object_linvel": SimpleNamespace(
        low=np.array([-0.5, -0.5, -2.0], dtype=np.float32),
        high=np.array([0.5, 0.5, 0.2], dtype=np.float32),
    ),
    "object_angvel": SimpleNamespace(
        low=np.full(dims.AngularVelocityDim.value, -1.0, dtype=np.float32),
        high=np.full(dims.AngularVelocityDim.value, 1.0, dtype=np.float32),
    ),
    "object_forces": SimpleNamespace(
        low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
        high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
    ),
    "object_masses": SimpleNamespace(
        low=np.array([0.025], dtype=np.float32),
        high=np.array([0.1], dtype=np.float32),
    ),
    "object_dims": SimpleNamespace(
        low=np.array([0.005, 0.005], dtype=np.float32),
        high=np.array([0.1, 0.1], dtype=np.float32),
    ),
    "object_scales": SimpleNamespace(
        low=np.array([0.5], dtype=np.float32),
        high=np.array([1.5], dtype=np.float32),
    ),
    "object_com": SimpleNamespace(
        low=np.array([-0.01, -0.01, -0.01], dtype=np.float32),
        high=np.array([0.01, 0.01, 0.01], dtype=np.float32),
    ),
}

goal_limits = {
    "goal_pos": SimpleNamespace(
        low=np.array([-0.2, -0.2, 0.0], dtype=np.float32),
        high=np.array([0.2, 0.2, 0.4], dtype=np.float32),
    ),
    "goal_orn": SimpleNamespace(
        low=-np.ones(4, dtype=np.float32),
        high=np.ones(4, dtype=np.float32),
    ),
    "goal_kps": SimpleNamespace(
        low=np.array([-0.3, -0.3, 0.0] * dims.NumKeypoints.value, dtype=np.float32),
        high=np.array([0.3, 0.3, 0.5] * dims.NumKeypoints.value, dtype=np.float32),
    ),
    "active_quat": SimpleNamespace(
        low=-np.ones(4, dtype=np.float32),
        high=np.ones(4, dtype=np.float32),
    ),
    "pivot_axel_vec": SimpleNamespace(
        low=np.full(dims.VecDim.value, -1.0, dtype=np.float32),
        high=np.full(dims.VecDim.value, 1.0, dtype=np.float32),
    ),
    "pivot_axel_pos": SimpleNamespace(
        low=np.full(dims.PosDim.value, -0.05, dtype=np.float32),
        high=np.full(dims.PosDim.value, 0.05, dtype=np.float32),
    ),
    "desired_sym_pivot_axel": SimpleNamespace(
        low=np.full(dims.VecDim.value + 1, -1.0, dtype=np.float32),
        high=np.full(dims.VecDim.value + 1, 1.0, dtype=np.float32),
    ),
}

cached_rand_obj_list = {
    # Test
    # 'box' : [
    #     [0.045, 0.045], [0.045, 0.050],
    # ],
    # 'capsule' : [
    #     [0.025, 0.001], [0.025, 0.003],
    # ],

    # Small set
    # 'capsule' : [
    #     [0.025, 0.001], [0.025, 0.003], [0.025, 0.005],
    #     [0.027, 0.001], [0.027, 0.003], [0.027, 0.005],
    #     [0.029, 0.001], [0.029, 0.003], [0.029, 0.005]
    # ],

    'capsule' : [
        [0.027, 0.001],
        [0.027, 0.003], [0.027, 0.005], [0.027, 0.007], [0.027, 0.009],
        [0.029, 0.001], [0.029, 0.003], [0.029, 0.005], [0.029, 0.007], [0.029, 0.009],
        [0.031, 0.001], [0.031, 0.003], [0.031, 0.005], [0.031, 0.007], [0.031, 0.009],
    ],
    'box' : [
        [0.045, 0.045], [0.045, 0.050], [0.045, 0.055],
        [0.050, 0.050], [0.050, 0.055], 
        [0.055, 0.055], 
    ],
}