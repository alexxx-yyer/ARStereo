import re
import cv2
import json
import imageio
import numpy as np

def pfm_reader(filename):
    file = open(filename, 'rb')
    color, width, height, scale, endian = None, None, None, None, None
    header = file.readline().rstrip()

    if header == b'PF':
        color = True
    elif header == b'Pf':
        color = False
    else:
        raise Exception('Not a PFM file.')

    dim_match = re.match(rb'^(\d+)\s(\d+)\s$', file.readline())

    if dim_match:
        width, height = map(int, dim_match.groups())
    else:
        raise Exception('Malformed PFM header.')

    scale = float(file.readline().rstrip())

    if scale < 0:
        endian = '<'
        scale = -scale
    else:
        endian = '>'

    data = np.fromfile(file, endian + 'f')
    shape = (height, width, 3) if color else (height, width)
    data = np.reshape(data, shape)
    data = np.flipud(data)

    return np.ascontiguousarray(data)

def kitti_disp_reader(filename, mask):
    disp = None
    if mask == 'all':
        disp = imageio.imread(filename).astype(np.float32) / 256
    elif mask == 'noc':
        disp = imageio.imread(filename.replace('disp_occ', 'disp_noc')).astype(np.float32) / 256
    else:
        raise Exception(f'Invalid mask name: {mask}.')

    valid = disp > 0

    return disp, valid.astype(np.float32)

def middlebury_disp_reader(filename, mask):
    disp = pfm_reader(filename)

    if 'disp0GT.pfm' in filename:
        nocc = imageio.imread(filename.replace('disp0GT.pfm', 'mask0nocc.png'))
    elif 'disp0.pfm' in filename:
        nocc = imageio.imread(filename.replace('disp0.pfm', 'mask0nocc.png'))
        
    valid = None

    if mask == 'all':
        valid = nocc > 0
    elif mask == 'noc':
        valid = nocc == 255
    else:
        raise Exception(f'Invalid mask name: {mask}.')

    return disp, valid.astype(np.float32)

def eth3d_disp_reader(filename, mask):
    disp = pfm_reader(filename)
    nocc = imageio.imread(filename.replace('disp0GT.pfm', 'mask0nocc.png'))
    valid = None

    if mask == 'all':
        valid = nocc > 0
    elif mask == 'noc':
        valid = nocc == 255
    else:
        raise Exception(f'Invalid mask name: {mask}.')

    return disp, valid.astype(np.float32)

def drivingstereo_disp_reader(filename, mask):
    disp = imageio.imread(filename).astype(np.float32)

    if  'full' in filename:
        disp = disp / 128
    elif 'half' in filename:
        disp = disp / 256

    valid = disp > 0

    return disp, valid.astype(np.float32)

def booster_disp_reader(filename, mask):
    disp = np.load(filename).astype(np.float32)
    valid = imageio.imread(filename.replace('disp_00.npy', 'mask_00.png'))
    valid = valid > 0

    return disp, valid.astype(np.float32)

def illumination_disp_reader(filename, mask=None):
    """ARSD: float32 disparity in ``disparity.npz`` (key ``disparity``) or a bare ``.npy``."""
    if filename.endswith('.npz'):
        with np.load(filename) as z:
            disp = z['disparity'].astype(np.float32)
    else:
        disp = np.load(filename).astype(np.float32)
    valid = (np.isfinite(disp) & (disp > 0)).astype(np.float32)
    return disp, valid


def crestereo_disp_reader(filename, mask=None):
    """CREStereo: disparity stored as uint16 PNG, scaled by 32."""
    disp = imageio.imread(filename).astype(np.float32) / 32.0
    valid = (np.isfinite(disp) & (disp > 0) & (disp < 512)).astype(np.float32)
    return disp, valid


def fsd_disp_reader(filename, mask=None):
    """FoundationStereo Dataset: disparity stored as 3-channel uint8 PNG.
    Official decoding: (R*255*255 + G*255 + B) / 1000.0
    See: https://github.com/NVlabs/FoundationStereo  Utils.depth_uint8_decoding
    """
    img = imageio.imread(filename)
    if img.ndim == 3:
        img = img.astype(np.float64)
        disp = (img[:, :, 0] * 255.0 * 255.0 + img[:, :, 1] * 255.0 + img[:, :, 2]) / 1000.0
    else:
        disp = img.astype(np.float64) / 1000.0
    disp = disp.astype(np.float32)
    valid = (np.isfinite(disp) & (disp > 0) & (disp < 512)).astype(np.float32)
    return disp, valid


def fallingthings_depth_reader(filename, mask=None):
    """FallingThings: depth stored as uint16 PNG in 1/100 cm units.
    mask dict must contain 'focal' and 'baseline_cm'.
    """
    depth = imageio.imread(filename).astype(np.float64)
    focal = mask['focal']
    baseline_cm = mask['baseline_cm']
    depth_cm = depth / 100.0
    disp = np.where(depth_cm > 0, focal * baseline_cm / depth_cm, 0).astype(np.float32)
    valid = (np.isfinite(disp) & (disp > 0) & (disp < 512)).astype(np.float32)
    return disp, valid


def vkitti2_depth_reader(filename, mask=None):
    """Virtual KITTI 2: depth stored as uint16 PNG in centimeters.
    65535 = sky/invalid. mask dict must contain 'focal' and 'baseline_cm'.
    """
    depth = imageio.imread(filename).astype(np.float64)
    focal = mask['focal']
    baseline_cm = mask['baseline_cm']
    disp = np.where((depth > 0) & (depth < 65535),
                    focal * baseline_cm / depth, 0).astype(np.float32)
    valid = (np.isfinite(disp) & (disp > 0) & (disp < 512)).astype(np.float32)
    return disp, valid


def transcene_disp_reader(filename, mask=None):
    """TranScene: foreground disparity stored as PFM.
    Uses foreground disparity which captures the transparent surface (glass/mirror).
    """
    disp = pfm_reader(filename).astype(np.float32)
    valid = (np.isfinite(disp) & (disp > 0) & (disp < 512)).astype(np.float32)
    return disp, valid