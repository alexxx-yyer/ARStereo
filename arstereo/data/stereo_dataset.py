import os
import copy
import torch
import numpy as np
import imageio.v3 as imageio
from glob import glob
from arstereo.utils.reader import *
from arstereo.utils.augmentor import Augmentor
import os.path as osp

class StereoDataset(torch.utils.data.Dataset):
    def __init__(self, sparse=False, aug_params=None, reader=None, mask=None):
        self.augmentor = None
        self.reader = reader
        self.mask = mask
        self.image_list = []
        self.disp_list = []

        if aug_params:
            self.augmentor = Augmentor(sparse, aug_params)

    def __len__(self):
        return len(self.image_list)

    def __mul__(self, v):
        copy_of_self = copy.deepcopy(self)
        copy_of_self.image_list = v * copy_of_self.image_list
        copy_of_self.disp_list = v * copy_of_self.disp_list

        return copy_of_self

    def __getitem__(self, index):
        left = imageio.imread(self.image_list[index][0]).astype(np.float32)[..., :3]
        right = imageio.imread(self.image_list[index][1]).astype(np.float32)[..., :3]
        disp, valid = self.reader(self.disp_list[index], self.mask)

        if self.augmentor:
            left, right, disp, valid = self.augmentor(name=self.image_list[index][0], left=left, right=right, disp=disp, valid=valid)

        left = torch.from_numpy(left).permute(2, 0, 1).float()
        right = torch.from_numpy(right).permute(2, 0, 1).float()
        disp = torch.from_numpy(disp)[None].float()
        valid = torch.from_numpy(valid)[None].float()

        return self.image_list[index][0], left, right, disp, valid

class KITTI(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/kitti', year='2015', split='training', mask='all'):
        super(KITTI, self).__init__(sparse=True, aug_params=aug_params, reader=kitti_disp_reader, mask=mask)
        assert os.path.exists(root)

        if year == '2012':
            left_list = sorted(glob(os.path.join(root, year, split, 'colored_0/*_10.png')))
            right_list = sorted(glob(os.path.join(root, year, split, 'colored_1/*_10.png')))
            if split == 'training':
                disp_list = sorted(glob(os.path.join(root, year, 'training', 'disp_occ/*_10.png')))
            else:
                disp_list = [os.path.join(root, year, 'training', 'disp_occ/000000_10.png')] * len(left_list)

        if year == '2015':
            left_list = sorted(glob(os.path.join(root, year, split, 'image_2/*_10.png')))
            right_list = sorted(glob(os.path.join(root, year, split, 'image_3/*_10.png')))
            if split == 'training':
                disp_list = sorted(glob(os.path.join(root, year, 'training', 'disp_occ_0/*_10.png')))
            else:
                disp_list = [os.path.join(root, year, 'training', 'disp_occ_0/000000_10.png')] * len(left_list)

        if year == 'all':
            left_list = sorted(glob(os.path.join(root, '2012', split, 'colored_0/*_10.png')))
            right_list = sorted(glob(os.path.join(root, '2012', split, 'colored_1/*_10.png')))
            if split == 'training':
                disp_list = sorted(glob(os.path.join(root, '2012', 'training', 'disp_occ/*_10.png')))
            else:
                disp_list = [os.path.join(root, year, 'training', 'disp_occ/000000_10.png')] * len(left_list)

            left_list += sorted(glob(os.path.join(root, '2015', split, 'image_2/*_10.png')))
            right_list += sorted(glob(os.path.join(root, '2015', split, 'image_3/*_10.png')))
            if split == 'training':
                disp_list += sorted(glob(os.path.join(root, '2015', 'training', 'disp_occ_0/*_10.png')))
            else:
                disp_list += [os.path.join(root, year, 'training', 'disp_occ_0/000000_10.png')] * len(left_list)

        assert len(left_list) == len(right_list) == len(disp_list)

        for _, (left, right, disp) in enumerate(zip(left_list, right_list, disp_list)):
            self.image_list += [[left, right]]
            self.disp_list += [disp]

class Middlebury(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/middlebury', year='MiddEval3', split='training', resolution='H', mask='noc'):
        super(Middlebury, self).__init__(sparse=True, aug_params=aug_params, reader=middlebury_disp_reader, mask=mask)
        assert os.path.exists(root)

        if year == 'MiddEval3':
            left_list = sorted(glob(os.path.join(root, year, split + resolution, '*/im0.png')))
            right_list = sorted(glob(os.path.join(root, year, split + resolution, '*/im1.png')))
            disp_list = sorted(glob(os.path.join(root, year, split + resolution, '*/disp0GT.pfm')))
        elif year == '2021':
            left_list = sorted(glob(os.path.join(root, year, 'data', '*/im0.png')))
            right_list = sorted(glob(os.path.join(root, year, 'data', '*/im1.png')))
            disp_list = sorted(glob(os.path.join(root, year, 'data', '*/disp0.pfm')))    

        assert len(left_list) == len(right_list) == len(disp_list)

        for _, (left, right, disp) in enumerate(zip(left_list, right_list, disp_list)):
            self.image_list += [[left, right]]
            self.disp_list += [disp]

class ETH3D(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/eth3d', split='training', mask='noc'):
        super(ETH3D, self).__init__(sparse=True, aug_params=aug_params, reader=eth3d_disp_reader, mask=mask)
        assert os.path.exists(root)

        left_list = sorted(glob(os.path.join(root, f'two_view_{split}', '*/im0.png')))
        right_list = sorted(glob(os.path.join(root, f'two_view_{split}', '*/im1.png')))
        disp_list = sorted(glob(os.path.join(root, 'two_view_training_gt', '*/disp0GT.pfm')))

        assert len(left_list) == len(right_list) == len(disp_list)

        for _, (left, right, disp) in enumerate(zip(left_list, right_list, disp_list)):
            self.image_list += [[left, right]]
            self.disp_list += [disp]

class DrivingStereo(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/drivingstereo', split='cloudy', mask=None, resolution='H'):
        super().__init__(sparse=True, aug_params=aug_params, reader=drivingstereo_disp_reader, mask=mask)
        assert os.path.exists(root)

        if resolution == 'F':
            res = 'full'
        elif resolution == 'H':
            res = 'half'

        left_list = sorted(glob(os.path.join(root, split, f'left-image-{res}-size/*.jpg')))
        right_list = sorted(glob(os.path.join(root, split, f'right-image-{res}-size/*.jpg')))
        disp_list = sorted(glob(os.path.join(root, split, f'disparity-map-{res}-size/*.png')))

        assert len(left_list) == len(right_list) == len(disp_list)

        for _, (left, right, disp) in enumerate(zip(left_list, right_list, disp_list)):
            self.image_list += [[left, right]]
            self.disp_list += [disp]

def sceneflow_disp_reader(filename, mask=None):
    disp = pfm_reader(filename).astype(np.float32)
    disp = np.abs(disp)  # SceneFlow PFM stores negative disparity
    valid = (np.isfinite(disp) & (disp < 512)).astype(np.float32)
    return disp, valid


class SceneFlow(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/sceneflow',
                 dstype='frames_finalpass', things_test=False):
        super().__init__(sparse=False, aug_params=aug_params, reader=sceneflow_disp_reader, mask=None)
        assert os.path.exists(root), f"SceneFlow root not found: {root}"
        self.dstype = dstype

        if things_test:
            self._add_things(root, "TEST")
        else:
            self._add_things(root, "TRAIN")
            self._add_monkaa(root, "TRAIN")
            self._add_driving(root, "TRAIN")

    def _add_things(self, root, split='TRAIN'):
        right_images = sorted(glob(osp.join(root, self.dstype, split, '*/*/right/*.png')))
        left_images = [im.replace('right', 'left') for im in right_images]
        disp_images = [im.replace(self.dstype, 'disparity').replace('.png', '.pfm') for im in left_images]
        for left, right, disp in zip(left_images, right_images, disp_images):
            self.image_list.append([left, right])
            self.disp_list.append(disp)

    def _add_monkaa(self, root, split="TRAIN"):
        left_images = sorted(glob(osp.join(root, self.dstype, split, '*/left/*.png')))
        right_images = [im.replace('left', 'right') for im in left_images]
        disp_images = [im.replace(self.dstype, 'disparity').replace('.png', '.pfm') for im in left_images]
        for left, right, disp in zip(left_images, right_images, disp_images):
            self.image_list.append([left, right])
            self.disp_list.append(disp)

    def _add_driving(self, root, split="TRAIN"):
        left_images = sorted(glob(osp.join(root, self.dstype, split, '*/*/*/left/*.png')))
        right_images = [im.replace('left', 'right') for im in left_images]
        disp_images = [im.replace(self.dstype, 'disparity').replace('.png', '.pfm') for im in left_images]
        for left, right, disp in zip(left_images, right_images, disp_images):
            self.image_list.append([left, right])
            self.disp_list.append(disp)


class SceneFlowSubset(StereoDataset):
    """SceneFlow subset version (flat FlyingThings3D_subset + cleanpass Monkaa/Driving).

    Expected layout:
        root/
        ├── FlyingThings3D_subset/
        │   ├── train/  (or val/)
        │   │   ├── image_clean/left/*.png, right/*.png
        │   │   └── disparity/left/*.pfm, right/*.pfm
        │   └── val/
        ├── Monkaa/
        │   ├── frames_cleanpass/scene/left/*.png
        │   └── disparity/scene/left/*.pfm
        └── Driving/
            ├── frames_cleanpass/*/*/*/left/*.png
            └── disparity/*/*/*/left/*.pfm
    """
    def __init__(self, aug_params=None,
                 root='datasets/sceneflow',
                 things_test=False):
        super().__init__(sparse=False, aug_params=aug_params, reader=sceneflow_disp_reader, mask=None)
        assert os.path.exists(root), f"SceneFlow subset root not found: {root}"

        if things_test:
            self._add_things(root, 'val')
        else:
            self._add_things(root, 'train')
            self._add_monkaa(root)
            self._add_driving(root)

    def _add_things(self, root, split='train'):
        left_images = sorted(glob(osp.join(root, 'FlyingThings3D_subset', split, 'image_clean/left/*.png')))
        right_images = [im.replace('/left/', '/right/') for im in left_images]
        disp_images = [im.replace('image_clean', 'disparity').replace('.png', '.pfm') for im in left_images]
        for left, right, disp in zip(left_images, right_images, disp_images):
            self.image_list.append([left, right])
            self.disp_list.append(disp)

    def _add_monkaa(self, root):
        left_images = sorted(glob(osp.join(root, 'Monkaa', 'frames_cleanpass', '*/left/*.png')))
        right_images = [im.replace('/left/', '/right/') for im in left_images]
        disp_images = [im.replace('frames_cleanpass', 'disparity').replace('.png', '.pfm') for im in left_images]
        for left, right, disp in zip(left_images, right_images, disp_images):
            self.image_list.append([left, right])
            self.disp_list.append(disp)

    def _add_driving(self, root):
        left_images = sorted(glob(osp.join(root, 'Driving', 'frames_cleanpass', '*/*/*/left/*.png')))
        right_images = [im.replace('/left/', '/right/') for im in left_images]
        disp_images = [im.replace('frames_cleanpass', 'disparity').replace('.png', '.pfm') for im in left_images]
        for left, right, disp in zip(left_images, right_images, disp_images):
            self.image_list.append([left, right])
            self.disp_list.append(disp)


class Booster(StereoDataset):
    def __init__(self, aug_params=None, root='datasets/booster_q', split='train', light='balanced', mask=None):
        super().__init__(sparse=True, aug_params=aug_params, reader=booster_disp_reader, mask=mask)
        assert os.path.exists(root)

        left_list = sorted(glob(os.path.join(root, split, light, '*/camera_00/*.png')))
        right_list = sorted(glob(os.path.join(root, split, light, '*/camera_02/*.png')))

        assert len(left_list) == len(right_list)

        for _, (left, right) in enumerate(zip(left_list, right_list)):
            self.image_list += [[left, right]]
            self.disp_list += [os.path.join(os.path.dirname(left.replace('camera_00', '')), 'disp_00.npy')]


class SceneFlowFull(StereoDataset):
    """Full SceneFlow (FlyingThings3D + Monkaa + Driving) with per-dataset subdirectories.

    Expected layout:
        root/
        ├── FlyingThings3D/
        │   ├── frames_cleanpass/TRAIN/A/0000/left/*.png
        │   └── disparity/TRAIN/A/0000/left/*.pfm
        ├── Monkaa/
        │   ├── frames_cleanpass/scene/left/*.png
        │   └── disparity/scene/left/*.pfm
        └── Driving/
            ├── frames_cleanpass/focal/direction/speed/left/*.png
            └── disparity/focal/direction/speed/left/*.pfm
    """
    def __init__(self, aug_params=None,
                 root='datasets/sceneflow',
                 dstype='frames_cleanpass', things_test=False):
        super().__init__(sparse=False, aug_params=aug_params,
                         reader=sceneflow_disp_reader, mask=None)
        assert os.path.exists(root), f"SceneFlow root not found: {root}"
        self.dstype = dstype

        if things_test:
            self._add_things(root, 'TEST')
        else:
            self._add_things(root, 'TRAIN')
            self._add_monkaa(root)
            self._add_driving(root)

    def _add_things(self, root, split='TRAIN'):
        left_images = sorted(glob(osp.join(
            root, 'FlyingThings3D', self.dstype, split, '*/*/left/*.png')))
        right_images = [im.replace('/left/', '/right/') for im in left_images]
        disp_images = [im.replace(self.dstype, 'disparity').replace('.png', '.pfm')
                       for im in left_images]
        for left, right, disp in zip(left_images, right_images, disp_images):
            self.image_list.append([left, right])
            self.disp_list.append(disp)

    def _add_monkaa(self, root):
        left_images = sorted(glob(osp.join(
            root, 'Monkaa', self.dstype, '*/left/*.png')))
        right_images = [im.replace('/left/', '/right/') for im in left_images]
        disp_images = [im.replace(self.dstype, 'disparity').replace('.png', '.pfm')
                       for im in left_images]
        for left, right, disp in zip(left_images, right_images, disp_images):
            self.image_list.append([left, right])
            self.disp_list.append(disp)

    def _add_driving(self, root):
        left_images = sorted(glob(osp.join(
            root, 'Driving', self.dstype, '*/*/*/left/*.png')))
        right_images = [im.replace('/left/', '/right/') for im in left_images]
        disp_images = [im.replace(self.dstype, 'disparity').replace('.png', '.pfm')
                       for im in left_images]
        for left, right, disp in zip(left_images, right_images, disp_images):
            self.image_list.append([left, right])
            self.disp_list.append(disp)


class Illumination(StereoDataset):
    def __init__(self, aug_params=None,
                 root='datasets/ARSD',
                 split='training', lights=None):
        super().__init__(sparse=False, aug_params=aug_params,
                         reader=illumination_disp_reader, mask=None)
        assert os.path.exists(root), f"Illumination root not found: {root}"

        if lights is None:
            lights = ['env_ambient_bright', 'env_ambient_dim', 'env_cool_window',
                      'env_high', 'env_low', 'env_mid', 'env_partial', 'env_warm_window']

        scenes = sorted(glob(os.path.join(root, split, '*')))
        for scene in scenes:
            frames = sorted(glob(os.path.join(scene, 'frame_*')))
            for frame in frames:
                gt_dir = os.path.join(frame, 'gt', 'left')
                disp_path = os.path.join(gt_dir, 'disparity.npz')  # released format
                if not os.path.exists(disp_path):
                    disp_path = os.path.join(gt_dir, 'disparity.npy')  # older local exports
                    if not os.path.exists(disp_path):
                        continue
                for light in lights:
                    left = os.path.join(frame, 'rgb', 'left', f'{light}.png')
                    right = os.path.join(frame, 'rgb', 'right', f'{light}.png')
                    if os.path.exists(left) and os.path.exists(right):
                        self.image_list.append([left, right])
                        self.disp_list.append(disp_path)


class CREStereo(StereoDataset):
    """CREStereo synthetic dataset."""
    def __init__(self, aug_params=None,
                 root='datasets/CREStereo',
                 subsets=None):
        super().__init__(sparse=False, aug_params=aug_params,
                         reader=crestereo_disp_reader, mask=None)
        assert os.path.exists(root), f"CREStereo root not found: {root}"

        if subsets is None:
            subsets = ['hole', 'reflective', 'shapenet', 'tree']

        for subset in subsets:
            subset_dir = os.path.join(root, subset)
            if not os.path.isdir(subset_dir):
                continue
            for chunk in sorted(os.listdir(subset_dir)):
                chunk_dir = os.path.join(subset_dir, chunk)
                if not os.path.isdir(chunk_dir):
                    continue
                left_images = sorted(glob(os.path.join(chunk_dir, '*_left.jpg')))
                for left in left_images:
                    uuid = os.path.basename(left).replace('_left.jpg', '')
                    right = os.path.join(chunk_dir, f'{uuid}_right.jpg')
                    disp = os.path.join(chunk_dir, f'{uuid}_left.disp.png')
                    if os.path.exists(right) and os.path.exists(disp):
                        self.image_list.append([left, right])
                        self.disp_list.append(disp)


class FoundationStereoDataset(StereoDataset):
    """FoundationStereo Dataset (FSD)."""
    def __init__(self, aug_params=None,
                 root='datasets/FSD'):
        super().__init__(sparse=False, aug_params=aug_params,
                         reader=fsd_disp_reader, mask=None)
        assert os.path.exists(root), f"FSD root not found: {root}"

        scenes = sorted([d for d in os.listdir(root)
                         if os.path.isdir(os.path.join(root, d))])
        for scene in scenes:
            data_dir = os.path.join(root, scene, 'dataset', 'data')
            if not os.path.isdir(data_dir):
                continue
            left_images = sorted(glob(os.path.join(data_dir, 'left', 'rgb', '*.jpg')))
            for left in left_images:
                fname = os.path.basename(left)
                stem = os.path.splitext(fname)[0]
                right = os.path.join(data_dir, 'right', 'rgb', fname)
                disp = os.path.join(data_dir, 'left', 'disparity', stem + '.png')
                if os.path.exists(right) and os.path.exists(disp):
                    self.image_list.append([left, right])
                    self.disp_list.append(disp)


class FallingThings(StereoDataset):
    """NVIDIA Falling Things (FAT) dataset."""
    FOCAL = 768.1605834960938
    BASELINE_CM = 6.0

    def __init__(self, aug_params=None,
                 root='datasets/FallingThings'):
        super().__init__(sparse=False, aug_params=aug_params,
                         reader=fallingthings_depth_reader,
                         mask={'focal': self.FOCAL, 'baseline_cm': self.BASELINE_CM})
        assert os.path.exists(root), f"FallingThings root not found: {root}"

        fat_root = os.path.join(root, 'fat')
        for split in ['single', 'mixed']:
            split_dir = os.path.join(fat_root, split)
            if not os.path.isdir(split_dir):
                continue
            for obj_dir in sorted(os.listdir(split_dir)):
                obj_path = os.path.join(split_dir, obj_dir)
                if not os.path.isdir(obj_path):
                    continue
                for scene in sorted(os.listdir(obj_path)):
                    scene_path = os.path.join(obj_path, scene)
                    if not os.path.isdir(scene_path):
                        continue
                    left_images = sorted(glob(os.path.join(scene_path, '*.left.jpg')))
                    for left in left_images:
                        right = left.replace('.left.jpg', '.right.jpg')
                        depth = left.replace('.left.jpg', '.left.depth.png')
                        if os.path.exists(right) and os.path.exists(depth):
                            self.image_list.append([left, right])
                            self.disp_list.append(depth)


class VirtualKITTI2(StereoDataset):
    """Virtual KITTI 2 dataset."""
    FOCAL = 725.0087
    BASELINE_CM = 53.2725

    def __init__(self, aug_params=None,
                 root='datasets/vkitti2'):
        super().__init__(sparse=False, aug_params=aug_params,
                         reader=vkitti2_depth_reader,
                         mask={'focal': self.FOCAL, 'baseline_cm': self.BASELINE_CM})
        assert os.path.exists(root), f"VirtualKITTI2 root not found: {root}"

        scenes = sorted([d for d in os.listdir(root)
                         if os.path.isdir(os.path.join(root, d))])
        for scene in scenes:
            scene_path = os.path.join(root, scene)
            conditions = sorted([d for d in os.listdir(scene_path)
                                 if os.path.isdir(os.path.join(scene_path, d))])
            for cond in conditions:
                rgb_dir = os.path.join(scene_path, cond, 'frames', 'rgb')
                depth_dir = os.path.join(scene_path, cond, 'frames', 'depth')
                left_dir = os.path.join(rgb_dir, 'Camera_0')
                right_dir = os.path.join(rgb_dir, 'Camera_1')
                depth_left_dir = os.path.join(depth_dir, 'Camera_0')
                if not all(os.path.isdir(d) for d in [left_dir, right_dir, depth_left_dir]):
                    continue
                left_images = sorted(glob(os.path.join(left_dir, 'rgb_*.jpg')))
                for left in left_images:
                    frame_id = os.path.basename(left).replace('rgb_', '').replace('.jpg', '')
                    right = os.path.join(right_dir, f'rgb_{frame_id}.jpg')
                    depth = os.path.join(depth_left_dir, f'depth_{frame_id}.png')
                    if os.path.exists(right) and os.path.exists(depth):
                        self.image_list.append([left, right])
                        self.disp_list.append(depth)


class TranScene(StereoDataset):
    """TranScene dataset for transparent/reflective surfaces (glass, mirrors).

    Expected layout:
        root/
        ├── TRAIN/
        │   ├── D/
        │   │   ├── 0000/
        │   │   │   ├── left/image/*.jpg, foreground/*.pfm, mask/*.png
        │   │   │   └── right/image/*.jpg
        └── TEST/
    """
    def __init__(self, aug_params=None,
                 root='datasets/TranScene',
                 split='TRAIN', groups=None):
        from arstereo.utils.reader import transcene_disp_reader
        super().__init__(sparse=False, aug_params=aug_params,
                         reader=transcene_disp_reader, mask=None)
        assert os.path.exists(root), f"TranScene root not found: {root}"

        split_dir = os.path.join(root, split)
        if groups is not None:
            # list(...) coerces OmegaConf ListConfig (yaml passes one here) to a
            # plain list; the old isinstance(list, tuple) check returned False
            # for ListConfig, wrapping the whole config as [ListConfig] and
            # breaking os.path.join below.
            all_groups = list(groups) if not isinstance(groups, str) else [groups]
        else:
            all_groups = sorted([d for d in os.listdir(split_dir)
                                 if os.path.isdir(os.path.join(split_dir, d))])
        for group in all_groups:
            group_dir = os.path.join(split_dir, group)
            scenes = sorted([d for d in os.listdir(group_dir)
                             if os.path.isdir(os.path.join(group_dir, d))])
            for scene in scenes:
                scene_dir = os.path.join(group_dir, scene)
                left_img_dir = os.path.join(scene_dir, 'left', 'image')
                right_img_dir = os.path.join(scene_dir, 'right', 'image')
                left_disp_dir = os.path.join(scene_dir, 'left', 'foreground')
                if not all(os.path.isdir(d) for d in [left_img_dir, right_img_dir, left_disp_dir]):
                    continue
                left_images = sorted(glob(os.path.join(left_img_dir, '*.jpg')))
                for left in left_images:
                    stem = os.path.splitext(os.path.basename(left))[0]
                    right = os.path.join(right_img_dir, f'{stem}.jpg')
                    disp = os.path.join(left_disp_dir, f'{stem}.pfm')
                    if os.path.exists(right) and os.path.exists(disp):
                        self.image_list.append([left, right])
                        self.disp_list.append(disp)