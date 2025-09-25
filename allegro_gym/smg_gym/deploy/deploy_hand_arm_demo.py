import isaacgym

from cri.robot import SyncRobot, AsyncRobot
from cri.controller import RTDEController
from ipdb import set_trace
import numpy as np
from threading import Thread
import math
from smg_gym.deploy.deploy import HardwarePlayer

# Robot arm checkpoints
# For static tcp
# object_height = 0
# offset = 0
# For dynamic tcp
object_height = 140
offset = 113
TCP = (-object_height*math.cos(45), -object_height* math.cos(45), offset, 0, 0, -45)
HOME = [365 + offset, -67, 349, -90, 0, -90]
PALM_UP = [365 + offset, -67, 349, -90, 0, -90]
PALM_DOWN = [365 + offset, -67, 349, 90, 0, 90]
BASE_DOWN = [365, + offset -67, 349, 0, 0, 90]
BASE_UP = [365 + offset, -67, 349, 180, 0, 90]
THUMB_UP = [365 + offset, -67, 349, 90, -90, 90]
THUMB_DOWN = [365 + offset, -67, 349, 90, 90, 90]

class Ur5AllegroPlayer(HardwarePlayer):

    def __init__(
        self,
        model_path, 
        axis,
    ):
    
        super(Ur5AllegroPlayer, self).__init__(
            model_path, 
            axis,
        )

        # Connect to robot
        self.ur5 = AsyncRobot(SyncRobot(RTDEController(ip='192.11.72.20')))
        
        # Setup robot frames
        self.base_frame = (0, 0, 0, 0, 0, 0)
        self.work_frame = (0, 0, 0, 0, 0, 0)
        self.tcp = TCP
        self.home_pose = PALM_DOWN
        self.transition_pose_1 = THUMB_UP
        self.transition_pose_2 = THUMB_DOWN
        self.setup_robot()

        # define trajectory 
                
        # Trajectory 1
        # self.trajectory = [PALM_DOWN, self.transition_pose_1, PALM_UP, self.transition_pose_2, PALM_DOWN]
        # self.rotate_axes = [[0.0, 0.0, 1.0] for _ in range(len(self.trajectory))]
        # self.speed = 50

        # Trajectory 2
        # self.trajectory = [PALM_DOWN, BASE_UP, BASE_DOWN, PALM_DOWN]
        # self.rotate_axes = [[0.0, 0.0, 1.0] for _ in range(len(self.trajectory))]
        # self.speed = 50

        # Trajectory 3
        self.trajectory = [PALM_DOWN, THUMB_UP, PALM_DOWN, THUMB_DOWN, PALM_DOWN]
        self.rotate_axes = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]
        self.speed = 27.5

        self.allegro_rotate_stream_run = False
        self.max_steps = np.inf

    def setup_robot(self):
        self.ur5.tcp = self.tcp
        self.ur5.axes = "sxyz"
        self.ur5.coord_frame = self.work_frame

    def __exit__(self, exc_type, exc_value, traceback):
        print('Exiting program and shutting down...')
        self.stop_program()

    def __del__(self):
        print('Allegro deleting, shutting down...')
        self.stop_program()

    def stop_program(self):
        if self.allegro_rotate_stream_run:
            self.allegro_rotate_stream_run = False

            if self.hand_rotate_stream.is_alive():
                self.hand_rotate_stream.join()

        super().close()
        self.ur5.close()
        print('Hand arm demo program closed.')

    def start_rotation(self):

        # Start the in hand rotation stream
        if not self.allegro_rotate_stream_run:
            self.hand_rotate_stream = Thread(None, self.run_rotate, args=('nn_policy',))
            self.hand_rotate_stream.start()
            self.allegro_rotate_stream_run = True
            print('Start Rotating...')

    def deploy(self):

        # Move to home pose
        print('Moving to home pose')
        self.ur5.linear_speed = 100
        self.ur5.angular_speed = 100
        self.ur5.move_linear(self.home_pose) 
        
        # Initialize the hand and put object in
        continue_flag = self.init_hand()
        if not continue_flag:
            self.stop_program()
            return None
        print('Current pivot axis ', self.pivot_axel_workframe)
        self.set_pivot_axis(self.rotate_axes[0])
        self.start_rotation()

        self.ur5.linear_speed = self.speed
        self.ur5.angular_speed = self.speed
        # Move through trajectory
        for hand_orientation, axis in zip(self.trajectory, self.rotate_axes):
            self.set_pivot_axis(axis)
            self.ur5.move_linear(hand_orientation)

            if self.exit_flag:
                self.stop_program()
                return None

        print('Moveing to home pose and ending hand arm demo...')
        self.ur5.linear_speed = 100
        self.ur5.angular_speed = 100
        self.ur5.move_linear(self.home_pose)
        self.exit_flag=True
        self.stop_program()
            
if __name__ == '__main__':
    
    directory = 'real_experiment_1'
    model_type = 'real_full_touch'
    observation_type = 'full_touch'

    model_path = f'/home/max-yang/Documents/Projects/allegro/smg_gym/smg_gym/ppo_adapt_helpers/runs/rand_axis/{directory}/{model_type}/{observation_type}/prioprio_adapt_policy_stage2_nn/best.pth'

    axis = [0.0, 0.0, 1.0]
    # axis = [0.0, 1.0, 0.0]
    # axis = [1.0, 0.0, 0.0]
    # axis = [0.5, -0.5, 0.7071] # 45 degrees away to thumb
    
    agent = Ur5AllegroPlayer(model_path, axis)
    agent.restore(model_path)
    agent.deploy()