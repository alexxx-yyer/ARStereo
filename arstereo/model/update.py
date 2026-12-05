import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import load_checkpoint_and_dispatch
from .module import *
from arstereo.utils.util import *

def pool2x(x):
    return F.avg_pool2d(x, 3, stride=2, padding=1)

def interp(x, dest):
    interp_args = {'mode': 'bilinear', 'align_corners': True}
    return F.interpolate(x, dest.shape[-2:], **interp_args)

class DispHead(nn.Module):
    def __init__(self, cfg):
        super(DispHead, self).__init__()
        self.conv1 = nn.Conv2d(cfg.pretrained_model.features, cfg.pretrained_model.features, 3, padding=1)
        self.conv2 = nn.Conv2d(cfg.pretrained_model.features, 1, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x)))

class ResidualConvUnit(nn.Module):
    def __init__(self, features, activation, bn):
        super().__init__()
        self.bn = bn
        self.groups = 1
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)

        if self.bn == True:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)

        self.activation = activation
        self.skip_add = nn.quantized.FloatFunctional()

    def forward(self, x):
        out = self.activation(x)
        out = self.conv1(out)

        if self.bn == True:
            out = self.bn1(out)
       
        out = self.activation(out)
        out = self.conv2(out)

        if self.bn == True:
            out = self.bn2(out)

        if self.groups > 1:
            out = self.conv_merge(out)

        return self.skip_add.add(out, x)

class StructureEncoder(nn.Module):
    def __init__(self, cfg):
        super(StructureEncoder, self).__init__()
        # ctx_mono input width: configurable via cfg.mono_ctx_dim (DAv3-native
        # default 256). Falls back to features//2 (= 128) for legacy configs.
        mono_ctx_dim = getattr(cfg, "mono_ctx_dim", cfg.pretrained_model.features // 2)
        self.convc1 = nn.Conv2d(mono_ctx_dim, cfg.pretrained_model.features // 2, 1, padding=0)
        self.convc2 = nn.Conv2d(cfg.pretrained_model.features // 2, cfg.pretrained_model.features // 2, 3, padding=1)
        self.convd1 = nn.Conv2d(1, cfg.pretrained_model.features // 2, 7, padding=3)
        self.convd2 = nn.Conv2d(cfg.pretrained_model.features // 2, cfg.pretrained_model.features // 2, 3, padding=1)
        self.conv = nn.Conv2d(cfg.pretrained_model.features, cfg.pretrained_model.features - 1, 3, padding=1)

        # Learnable tilt sensitivity for the normal-domain structure channel.
        # diff = 1 - <n_depth, n_disp> is O((s*grad)^2) in smooth regions, so a
        # fixed s=1 quadratically suppresses the signal everywhere but strong
        # depth edges. Scaling the gradients by s (equivalently setting z=1/s,
        # since the subsequent normalize is scale-invariant) moves the operating
        # point; softplus keeps it positive. Init raw=4 -> s ~ 4.0.
        self.tilt_scale = nn.Parameter(torch.tensor(4.0))

    @staticmethod
    def _sobel_grad(x):
        kernel_x = x.new_tensor([
            [-1.0, 0.0, 1.0],
            [-2.0, 0.0, 2.0],
            [-1.0, 0.0, 1.0],
        ]).view(1, 1, 3, 3) / 8.0
        kernel_y = x.new_tensor([
            [-1.0, -2.0, -1.0],
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 1.0],
        ]).view(1, 1, 3, 3) / 8.0

        x = F.pad(x, (1, 1, 1, 1), mode='replicate')
        grad_x = F.conv2d(x, kernel_x)
        grad_y = F.conv2d(x, kernel_y)
        return grad_x, grad_y

    def _normal_from_scalar(self, x):
        grad_x, grad_y = self._sobel_grad(x)
        s = F.softplus(self.tilt_scale)
        normal = torch.cat([-grad_x * s, -grad_y * s, torch.ones_like(x)], dim=1)
        return F.normalize(normal, dim=1, eps=1e-6)

    def forward(self, ctx, norm_depth, norm_disp):
        normal_depth = self._normal_from_scalar(norm_depth)
        normal_disp = self._normal_from_scalar(norm_disp)
        # Metric-free local surface disagreement. 0 means aligned surface
        # direction; larger values mean the mono prior and current disparity
        # induce different normalized local normals.
        diff = 1.0 - (normal_depth * normal_disp).sum(dim=1, keepdim=True)
        diff = diff.clamp(0.0, 2.0)

        c = F.relu(self.convc1(ctx), True)
        c = F.relu(self.convc2(c), True)
        d = F.relu(self.convd1(diff), True)
        d = F.relu(self.convd2(d), True)

        out = torch.cat((c, d), dim=1)
        out = F.relu(self.conv(out), True)

        return torch.cat((out, diff), dim=1)

class MotionEncoder(nn.Module):
    def __init__(self, cfg):
        super(MotionEncoder, self).__init__()
        cor_plane = (cfg.gwc_group + 1) * (2 * cfg.corr_radius + 1) * cfg.corr_level
        self.convc1 = nn.Conv2d(cor_plane, cfg.pretrained_model.features // 2, 1, padding=0)
        self.convc2 = nn.Conv2d(cfg.pretrained_model.features // 2, cfg.pretrained_model.features // 2, 3, padding=1)
        self.convd1 = nn.Conv2d(1, cfg.pretrained_model.features // 2, 7, padding=3)
        self.convd2 = nn.Conv2d(cfg.pretrained_model.features // 2, cfg.pretrained_model.features // 2, 3, padding=1)
        self.conv = nn.Conv2d(cfg.pretrained_model.features, cfg.pretrained_model.features - 1, 3, padding=1)
    
    def forward(self, corr, disp):
        cor = F.relu(self.convc1(corr), True)
        cor = F.relu(self.convc2(cor), True)
        dis = F.relu(self.convd1(disp), True)
        dis = F.relu(self.convd2(dis), True)

        out = torch.cat([cor, dis], dim=1)
        out = F.relu(self.conv(out), True)

        return torch.cat([out, disp], dim=1)

class PromptStereoRecurrentUnit(nn.Module):
    def __init__(self, cfg, features, activation=nn.ReLU(False), deconv=False, bn=False, expand=False, align_corners=True, motion=False, size=None):
        super(PromptStereoRecurrentUnit, self).__init__()
        self.deconv = deconv
        self.expand = expand
        self.align_corners = align_corners
        self.size = size
        self.groups = 1

        out_features = features
        if self.expand == True:
            out_features = features // 2
        
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True, groups=1)
        self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn)

        if motion:
            self.resConfUnitStructure = nn.Sequential(
                BasicConv(features, features, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0)
                )
            
            self.resConfUnitMotion = nn.Sequential(
                BasicConv(features, features, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0)
                )

        self.skip_add = nn.quantized.FloatFunctional()

    def forward(self, *xs, structure=None, motion=None, size=None):
        output = xs[0]

        if len(xs) == 2:
            res = self.resConfUnit1(xs[1])
            output = self.skip_add.add(output, res)

        output = self.resConfUnit2(output)

        if (size is None) and (self.size is None):
            modifier = {"scale_factor": 2}
        elif size is None:
            modifier = {"size": self.size}
        else:
            modifier = {"size": size}

        if motion is not None:
            
            structure = self.resConfUnitStructure(structure)
            output = self.skip_add.add(output, structure)
            
            motion = self.resConfUnitMotion(motion)
            output = self.skip_add.add(output, motion)

        output = self.out_conv(output)

        return output

class MultiPromptUpdateBlock(nn.Module):
    def __init__(self, cfg, pretrained_state=None):
        super(MultiPromptUpdateBlock, self).__init__()
        self.stereo_pru = nn.ModuleList([PromptStereoRecurrentUnit(cfg, features=cfg.pretrained_model.features, bn=cfg.pretrained_model.use_bn, motion=(i == 0)) for i in range(len(cfg.pretrained_model.out_channels))])
        self.structure_encoder = StructureEncoder(cfg)
        self.motion_encoder = MotionEncoder(cfg)
        self.disp_head = DispHead(cfg)
        self.mask = nn.Sequential(
            nn.Conv2d(cfg.pretrained_model.features, cfg.pretrained_model.features, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(cfg.pretrained_model.features, (2 ** cfg.n_downsample ** 2) * 9, 1, padding=0)
        )

        self.update = nn.ModuleList([
            nn.Sequential(
                BasicConv(cfg.pretrained_model.features * (2 + (i == 0)), cfg.pretrained_model.features, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(cfg.pretrained_model.features, cfg.pretrained_model.features, kernel_size=1, stride=1, padding=0),
                nn.Sigmoid()                
            ) for i in range(len(cfg.pretrained_model.out_channels))
        ])

        if pretrained_state:
            block_state = self.state_dict()
            new_dict = {}

            for i in range(len(cfg.pretrained_model.out_channels)):
                ref_name = f'scratch.refinenet{i + 1}'
                for module_name in ['mono_pru', 'stereo_pru']:
                    tar_name = f'{module_name}.{i}'

                    for k, v in pretrained_state.items():
                        if k.startswith(ref_name):
                            new_k = k.replace(ref_name, tar_name)
                            if new_k in block_state:
                                new_dict[new_k] = v
                
            block_state.update(new_dict)
            self.load_state_dict(block_state, strict=True)

    def forward(self, net, corr, disp, ctx, norm_depth):
        norm_disp, _, _ = normalize_disparity(disp)
        structure = self.structure_encoder(ctx, norm_depth, norm_disp)
        motion = self.motion_encoder(corr, disp)

        for i in reversed(range(len(net))):
            if (i == len(net) - 1):
                z = self.update[i](torch.cat([net[i], pool2x(net[i - 1])], dim=1))
                net[i] = (1 - z) * net[i] + z * (self.stereo_pru[i](net[i]))
            elif (i == 0):
                z = self.update[i](torch.cat([net[i], structure, motion], dim=1))
                net[i] = (1 - z) * net[i] + z * (self.stereo_pru[i](net[i], interp(net[i + 1], net[i]), structure=structure, motion=motion))
            else:
                z = self.update[i](torch.cat([net[i], pool2x(net[i - 1])], dim=1))
                net[i] = (1 - z) * net[i] + z * (self.stereo_pru[i](net[i], interp(net[i + 1], net[i])))

        delta_disp = self.disp_head(net[0])
        mask = .25 * self.mask(net[0])

        return net, delta_disp, mask
