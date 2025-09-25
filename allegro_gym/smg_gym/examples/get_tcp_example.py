import rospy

import sys
sys.path.append("/home/max-yang/anaconda3/envs/rosallegro/lib/python3.9/site-packages/")

import kdl_parser_py.urdf as kdl_urdf
import PyKDL as kdl

# Load URDF
(robot_ok, robot_tree) = kdl_urdf.treeFromFile("smg_gym/assets/robot_assets/allegro_hora/allegro_digitac_v2_inw.urdf")
if not robot_ok:
    rospy.logerr("Failed to parse URDF file")
    exit()

# Extract Chain from Tree
# index_chain = robot_tree.getChain("palm_link", "link_3.0_tip")  # Replace with your base and TCP link names
index_chain = robot_tree.getChain("base_link", "link_3_tcp")
thumb_chain = robot_tree.getChain("base_link", "link_15_tcp")
middle_chain = robot_tree.getChain("base_link", "link_7_tcp")
pinky_chain = robot_tree.getChain("base_link", "link_11_tcp")

# Forward Kinematics Solver
index_fk_solver = kdl.ChainFkSolverPos_recursive(index_chain)
thumb_fk_solver = kdl.ChainFkSolverPos_recursive(thumb_chain)
middle_fk_solver = kdl.ChainFkSolverPos_recursive(middle_chain)
pinky_fk_solver = kdl.ChainFkSolverPos_recursive(pinky_chain)

joint_pos = [-0.0048,  1.1886,  0.5068,  0.2981,  1.2478,  0.9452,  0.3797,  0.2190,
        -0.0337,  0.9848,  0.3619,  0.2413,  0.0048,  1.2997,  0.3909,  0.3454]

# Assuming you have a list of joint positions
index_joint_positions = joint_pos[0:4]  
thumb_joint_positions = joint_pos[4:8]  
middle_joint_positions = joint_pos[8:12]  
pinky_joint_positions = joint_pos[12:16]  

index_jnt_array = kdl.JntArray(len(index_joint_positions))
thumb_jnt_array = kdl.JntArray(len(thumb_joint_positions))
middle_jnt_array = kdl.JntArray(len(middle_joint_positions))
pinky_jnt_array = kdl.JntArray(len(pinky_joint_positions))

for i, (index_pos, thumb_pos, middle_pos, pinky_pos) in enumerate(zip(index_joint_positions, thumb_joint_positions, middle_joint_positions, pinky_joint_positions)):
    index_jnt_array[i] = index_pos
    thumb_jnt_array[i] = thumb_pos
    middle_jnt_array[i] = middle_pos
    pinky_jnt_array[i] = pinky_pos

# Compute Forward Kinematics
index_end_effector_frame = kdl.Frame()
index_fk_solver.JntToCart(index_jnt_array, index_end_effector_frame)

# Extract Position and Orientation
position = index_end_effector_frame.p
orientation = index_end_effector_frame.M.GetQuaternion()  # Quaternion representation

print("Index Position:", position)
# print("Orientation:", orientation)

# Compute Forward Kinematics
thumb_end_effector_frame = kdl.Frame()
thumb_fk_solver.JntToCart(thumb_jnt_array, thumb_end_effector_frame)

# Extract Position and Orientation
position = thumb_end_effector_frame.p
orientation = thumb_end_effector_frame.M.GetQuaternion()  # Quaternion representation

print("Thumb Position:", position)
# print("Orientation:", orientation)

# Compute Forward Kinematics
middle_end_effector_frame = kdl.Frame()
middle_fk_solver.JntToCart(middle_jnt_array, middle_end_effector_frame)

# Extract Position and Orientation
position = middle_end_effector_frame.p
orientation = middle_end_effector_frame.M.GetQuaternion()  # Quaternion representation

print("Middle Position:", position)
# print("Orientation:", orientation)

# Compute Forward Kinematics
pinky_end_effector_frame = kdl.Frame()
pinky_fk_solver.JntToCart(pinky_jnt_array, pinky_end_effector_frame)

# Extract Position and Orientation
position = pinky_end_effector_frame.p
orientation = pinky_end_effector_frame.M.GetQuaternion()  # Quaternion representation

print("Pinky Position:", position)
# print("Orientation:", orientation)
