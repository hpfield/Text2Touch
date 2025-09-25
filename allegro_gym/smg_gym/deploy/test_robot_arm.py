from cri.robot import SyncRobot, AsyncRobot
from cri.controller import RTDEController
import time
from ipdb import set_trace
import math

base_frame = (0, 0, 0, 0, 0, 0)
work_frame = (0, 0, 0, 0, 0, 0)
tcp = (0, 0, 0, 0, 0, -45)
palm_up = [365, -67, 349, -90, 0, -90]
palm_down = [365, -67, 349, 90, 0, 90]
base_down = [365, -67, 349, 0, 0, 90]
base_up = [365, -67, 349, 180, 0, 90]
thumb_up = [365, -67, 349, 90, -90, 90]
thumb_down = [365, -67, 349, 90, 90, 90]
home_pose = palm_down
transition_pose = thumb_up.copy()

trajectory = [palm_down, base_up, base_down, palm_down]


with AsyncRobot(SyncRobot(RTDEController(ip='192.11.72.20'))) as robot:
    time.sleep(1)

    robot.tcp = tcp # 60 if tcp at the center of the hemisphere, otherwise 75 is keeping the tcp on the skin
    # 85mm is true tcp but when rotating at large angles, it might crush the sensor
    robot.axes = "sxyz"
    robot.linear_speed = 100
    robot.angular_speed = 100
    robot.coord_frame = work_frame
    robot.move_linear(home_pose) 
    print('Moved to home position', robot.pose)
    set_trace()

    # Start rotating speed
    robot.linear_speed = 50
    robot.angular_speed = 50

    for hand_orientation in trajectory:
        print(f'Moving to {hand_orientation}')
        robot.move_linear(hand_orientation)

    # # Move to palm up position
    # print('Moving to palm up orientation')
    # robot.move_linear(palm_up) 
    # set_trace()

    # # Move to palm down
    # print('Moving to to palm down orientation')
    # robot.move_linear(transition_pose) 
    # robot.move_linear(palm_down) 
    # set_trace()

    # # Move to base down position
    # print('Moved to base up orientation', robot.pose)
    # robot.move_linear(base_up) 
    # set_trace()
    
    # # Move to base up
    # print('Moved to base down orientation', robot.pose)
    # robot.move_linear(base_down) 
    # set_trace()

    # # Move to palm down
    # print('Moved to palm down orientation', robot.pose)
    # robot.move_linear(palm_down) 
    # set_trace()

    # print('Move to home pose')
    # robot.move_linear(transition_pose) 
    # robot.move_linear(palm_up) 

    print('Move to home pose')
    robot.move_linear(home_pose) 