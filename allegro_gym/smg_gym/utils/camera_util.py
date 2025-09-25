import cv2
import numpy as np

def process_image(
    image,
    gray=True,
    bbox=None,
    dims=None,
    stdiz=False,
    normlz=False,
    blur=None,
    thresh=None,
    circle_mask_radius=None,
    **kwargs
):
    ''' Process raw image (e.g., before applying to neural network).
    '''
    if gray:
        # Convert to gray scale
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Add channel axis
        image = image[..., np.newaxis]

    if blur is not None:
        image = image.astype('uint8')
        image = cv2.medianBlur(image, blur)

    if bbox is not None:
        # Crop to specified bounding box
        x0, y0, x1, y1 = bbox
        image = image[y0:y1, x0:x1]

    if circle_mask_radius is not None:
        image = apply_circle_mask(image, circle_mask_radius)

    if thresh is not None:
        # Use adaptive thresholding to create binary image
        image = threshold_image(image, thresh)
        image = image[..., np.newaxis]

    if dims is not None:
        if isinstance(dims, list):
            dims = tuple(dims)

        # Resize to specified dims
        image = cv2.resize(image, dims, interpolation=cv2.INTER_AREA)

        # Add channel axis
        if len(image.shape) < 3:
            image = image[..., np.newaxis]

    if stdiz:
        # Convert to float and standardise on a per frame basis
        # position of this is important
        image = per_image_standardisation(image.astype(np.float32))

    if normlz:
        # Convert to float and standardise on a per frame basis
        # position of this is important
        image = image.astype(np.float32) / 255.0

    return image

def apply_circle_mask(image, radius=110):
    hh, ww = image.shape[:2]
    hc = hh // 2
    wc = ww // 2

    mask = np.ones(shape=(hh, ww))
    mask = cv2.circle(
        mask,
        (wc, hc),
        radius, 0, -1
    )

    image[mask == 1] = 0
    return image

def threshold_image(image, thresh_params=[45, -4]):
    image = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, thresh_params[0], thresh_params[1]
    )
    return image

def per_image_standardisation(image):
    mean = np.mean(image, axis=(0, 1), keepdims=True)
    std = np.sqrt(((image - mean)**2).mean(axis=(0, 1), keepdims=True))
    t_image = (image - mean) / (std+1e-6)
    return t_image


class CameraSensor:
    def __init__(
        self,
        source=0,
        auto_exposure_mode=1,
        frame_size=[640, 480],
        exposure=500,
        brightness=0,
    ):
        self.cam = cv2.VideoCapture(source)
        flag = self.cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto_exposure_mode)
        flag = self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, frame_size[0])
        flag = self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_size[1])
        flag = self.cam.set(cv2.CAP_PROP_EXPOSURE, exposure)
        flag = self.cam.set(cv2.CAP_PROP_BRIGHTNESS, brightness)

        
        for _ in range(5):
            self.cam.read()  # Hack - camera transient

    def get_image(self):
        _, img = self.cam.read()
        return img

