import os
from collections import deque
import cv2
import numpy as np
from threading import Thread
import time

import torch
from torch.autograd import Variable

from smg_gym.utils.camera_util import CameraSensor
from smg_gym.utils.camera_util import process_image

from skimage.metrics import structural_similarity as ssim

#  from tactile_image_processing.image_processing_utils import list_camera_sources

# from tactile_image_processing.image_transforms import process_image

from smg_gym.utils.tactile_learning_utils.models import create_model
from smg_gym.utils.tactile_learning_utils.misc import load_json_obj
from smg_gym.utils.tactile_learning_utils.utils_learning import FTPoseEncoder
from smg_gym.utils.transforms import euler2mat

# from ft_prediction.learning.setup_learning import parse_args
# from ft_prediction.learning.setup_learning import setup_task
# from ft_prediction.learning.utils_learning import make_save_dir_str

# TODO: Figure out nice way of achieving this
# from ft_learn.utils.minitip_sensor_parameters import BOUNDING_BOXES
# from ft_learn.utils.minitip_sensor_parameters import CIRCLE_MASK_RADIUS
# from ft_learn.utils.minitip_sensor_parameters import FRAME_SIZE
# from ft_learn.utils.minitip_sensor_parameters import BRIGHTNESS
# from ft_learn.utils.minitip_sensor_parameters import CONTRAST
# from ft_learn.utils.minitip_sensor_parameters import EXPOSURE
# from ft_learn.utils.minitip_sensor_parameters import IS_COLOR

BASE_MODEL_PATH = '/home/max-yang/Documents/Projects/tactile_forces/allegro_tips/'

def make_sensor(source):
    sensor = CameraSensor(
        source=source,
        auto_exposure_mode=1,
        frame_size=[640, 480],
        exposure=312.5,
        brightness=64,
    )
    return sensor

def process_contact_img(img):
    return process_image(
            img,
            gray=True,
            blur=11,
            thresh=[55, -2],
            dims=[240,135]
        )

class MultiDigitac(object):
    def __init__(self, sensor_source_ids=[], sensor_names=[], display_sensor=False):

        # Define sensors 
        self.source_ids = sensor_source_ids
        self.num_sensors = len(self.source_ids)
        self.display_sensor=display_sensor
    
        # Data buffers
        self.ft_streams = []
        self.predictions_dicts = [None] * self.num_sensors
        self.ssims = [None] * self.num_sensors
        self.bool_contacts  = [None] * self.num_sensors
        self.contact_pose = [None] * self.num_sensors
        self.local_contact_force = [None] * self.num_sensors
        self.tip_contact_force = [None] * self.num_sensors
        self.contact_force_pose = [None] * self.num_sensors
        self.contact_force_mags = [None] * self.num_sensors
        self.raw_images = [None] * self.num_sensors
        self.contact_detect_imgs = [None] * self.num_sensors
        self.fps = [deque(maxlen=30)]*4

        # create the sensor
        print("Creating sensors...")
        self.sensors = []
        for source in self.source_ids:
            sensor = make_sensor(source)
            self.sensors.append(sensor)
        print("Sensor created.")

        # Get master images for ssim 
        self.master_imgs = []
        for sensor in self.sensors:
            master_img = sensor.get_image()
            master_img = process_contact_img(
                    master_img,
                )
            self.master_imgs.append(master_img)

        # create the models
        async_data = "non_async"
        task = "linshear_surface_3d"
        model_type = "simple_cnn"
        sensor_type = "nanoTip"
        self.device = "cuda"
        print(f'device = {self.device}')

        self.models = []
        self.label_encoders = []
        for sensor_name in sensor_names:
 
            # set save dir
            save_dir = os.path.join(BASE_MODEL_PATH, sensor_name, 'model', async_data, task, sensor_type, model_type)

            # Load parameters
            network_params = load_json_obj(os.path.join(save_dir, 'model_params'))
            ft_pose_params = load_json_obj(os.path.join(save_dir, 'ft_pose_params'))
            ft_pose_limits = [
                ft_pose_params['pose_llims'],
                ft_pose_params['pose_ulims'],
                ft_pose_params['ft_llims'],
                ft_pose_params['ft_ulims'],
            ]
            self.processing_params = load_json_obj(os.path.join(save_dir, 'image_processing_params'))

            in_dim = self.processing_params['dims']
            in_channels = 1
            out_dim = 8
            self.pose_labels = ['z', 'Rx', 'Ry']
            self.force_labels = ['Fx', 'Fy', 'Fz']
            label_names = self.pose_labels + self.force_labels

            # create the model
            model = create_model(
                in_dim,
                in_channels,
                out_dim,
                network_params,
                saved_model_dir=save_dir,  
                device=self.device
            )
            model.eval()
            self.models.append(model)

            label_encoder = FTPoseEncoder(label_names, ft_pose_limits, self.device)
            self.label_encoders.append(label_encoder)

        self.ft_stream_run = False
        self.program_stop = False
        
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        print('exiting...')
        self.close()

    def start(self):
        if not self.ft_streams:
            for idx in range(self.num_sensors):
                ft_stream = Thread(None, self.run_inference_loop, args=(idx,))
                self.ft_streams.append(ft_stream)
                print('Starting stream, ', idx)

            self.ft_stream_run = True
            
            for stream in self.ft_streams:
                stream.start()

            if self.display_sensor:
                self.display_stream = Thread(None, self.run_display_loop)
                self.display_stream.start()

            print('prediction loop running')

    def close(self):

        # Terminates resources if they are running
        if self.ft_stream_run:
            self.stop_inference_loop()
        
        # Joins image stream thread
        for stream in self.ft_streams:
            stream.join()    

        if self.display_sensor:
            self.display_stream.join()

        print('thread joined successfully')
        
        cv2.destroyAllWindows()
        print('CV windows closed.')

    def run_inference_loop(self, cam_idx):
        
        while self.ft_stream_run:
            t0 = time.time()

            # get raw image
            self.raw_images[cam_idx] = self.sensors[cam_idx].get_image()

            # get tactile prediction
            self.process_tactile_predictions(cam_idx)
            self.process_contact_predcitions(cam_idx)

            self.fps[cam_idx].append(1.0 / (time.time() - t0))
            
        self.program_stop = True
    
    def run_display_loop(self,):
        while self.ft_stream_run:
            self.display()

    def stop_inference_loop(self):
        self.ft_stream_run = False

    def process_tactile_predictions(self, cam_idx):

        # process image using same params as training
        processed_image = process_image(
            self.raw_images[cam_idx],
            gray=True,
            **self.processing_params
        )

        # put the channel into first axis because pytorch
        processed_image = np.rollaxis(processed_image, 2, 0)

        # add batch dim
        processed_image = processed_image[np.newaxis, ...]

        # convert np array image to torch tensor
        model_input = Variable(torch.from_numpy(processed_image)).float().to(self.device)
        raw_predictions = self.models[cam_idx](model_input)
        self.predictions_dicts[cam_idx] = self.label_encoders[cam_idx].decode_label(raw_predictions)

        for label_name in self.label_encoders[cam_idx].target_label_names:
            self.predictions_dicts[cam_idx][label_name] = self.predictions_dicts[cam_idx][label_name].detach().cpu().numpy()
    
    def process_contact_predcitions(self, cam_idx):

        self.contact_detect_imgs[cam_idx] = process_contact_img(
                self.raw_images[cam_idx],
            )
            
        # Get ssim and contact information
        self.ssims[cam_idx] = ssim(np.squeeze(self.master_imgs[cam_idx]), 
                            np.squeeze(self.contact_detect_imgs[cam_idx]), 
                            data_range=255, 
                            multichannel=False)
        
        # Get contact predictions depending on SSIM
        if  self.ssims[cam_idx] <= 0.6:
            self.bool_contacts[cam_idx] = 1
        else:
            self.bool_contacts[cam_idx] = 0

    def display(self):
        display_frames = []
        for i, frame in enumerate(self.contact_detect_imgs):
            if frame is not None:
                display_frames.append(frame)
            else:
                return None
            
        display_frames = np.concatenate(display_frames, axis=1)
        master_images = np.concatenate(self.master_imgs, axis=1)
        display_frames = np.concatenate([display_frames, master_images], axis=0)
        cv2.imshow("Camera images", display_frames)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.ft_stream_run = False

    def is_dectecting(self):
        if all(self.ssims):
            return True
        else:
            return False

    def get_predictions(self):
        return self.predictions_dicts
    
    def get_tactile(self):
        for i, prediction_dict in enumerate(self.predictions_dicts):
            self.contact_pose[i] = [prediction_dict['Ry'][0], -prediction_dict['Rx'][0]] 
            self.local_contact_force[i] = [prediction_dict['Fx'][0], prediction_dict['Fy'][0], prediction_dict['Fz'][0]] 

            # contact_point = np.array([0.0, 0.0, 0.02])
            rot_mat = euler2mat([0.0, 0.0, 0.0,  self.contact_pose[i][0], self.contact_pose[i][1], 0.0])[:3, :3]

            # print('local ontact force {}: ['.format(i) + ', '.join(f'{force:.4f}' for force in local_contact_force))

            # x, y, z = np.dot(contact_point, rot_mat)
            self.tip_contact_force[i] = np.dot(self.local_contact_force[i], rot_mat)
            self.contact_force_mags[i] = np.linalg.norm(self.local_contact_force[i])

            # tip_force_tcpframe = self.tip_contact_force[i]
            # contact_force_r = np.linalg.norm(tip_force_tcpframe)
            # contact_force_theta = np.arctan2(tip_force_tcpframe[1], tip_force_tcpframe[0])
            # contact_force_phi = np.arccos(tip_force_tcpframe[2] / contact_force_r) 
            # self.contact_force_pose[i] = np.rad2deg([contact_force_theta, contact_force_phi])

            # print('Contact force {}: ['.format(i) + ', '.join(f'{force:.4f}' for force in self.contact_force[i]))

        return self.contact_pose, self.local_contact_force, self.tip_contact_force, self.contact_force_mags

    def get_contacts(self):
        return self.ssims, self.bool_contacts
    
    def get_fps(self):
        return [np.mean(np.array(self.fps[i])) for i in range(self.num_sensors)]
    
    def save_tactile_img(self, path):
        for i, frame in enumerate(self.contact_detect_imgs):
            cv2.imwrite(os.path.join(path, 'image_{}.png'.format(i)), frame)

if __name__ == '__main__':

    # sensors: [pinky, middle, index, thumb]
    rate = 30
    sensor_source_ids = [2, 4, 6, 8]
    sensor_names = ['tip_4', 'tip_3', 'tip_6', 'tip_1']
    finger_names = ['pinky', 'middle', 'index','thumb']
    tactip =  MultiDigitac(sensor_source_ids, sensor_names, display_sensor=True)
    tactip.start()

    try:
        while not tactip.program_stop:
            if not tactip.is_dectecting():
                print('waiting...')
            else:
                contact_pose, local_contact_force, tip_contact_force, contact_force_mags = tactip.get_tactile()
                for i in range(len(sensor_source_ids)):
                    print('Contact pose {}: ['.format(finger_names[i]) + ', '.join(f'{pose:.4f}' for pose in contact_pose[i]) + ']')
                for i in range(len(sensor_source_ids)):
                    print('Local contact force {}: ['.format(finger_names[i]) + ', '.join(f'{force:.4f}' for force in local_contact_force[i]) + ']')
                    print('TCP Contact force {}: ['.format(finger_names[i]) + ', '.join(f'{force:.4f}' for force in tip_contact_force[i]) + ']')
                for i in range(len(sensor_source_ids)):
                    print('Contact force mags {}: {:.4f}'.format(finger_names[i], contact_force_mags[i]))
                current_ssim, current_contacts = tactip.get_contacts()
                print('ssim = [' + ', '.join(f'{ssim_value:.4f}' for ssim_value in current_ssim) + '] contacts {}'.format(current_contacts))
                print('FPS = [' + ', '.join(f'{fps:.2f}' for fps in tactip.get_fps()) + ']')

            time.sleep(1/rate)

        tactip.stop_inference_loop()
        tactip.close()

    except KeyboardInterrupt:
        tactip.stop_inference_loop()
        tactip.close()

    print('program stopped')
