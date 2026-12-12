"""TCLNet architecture with SINet-compatible outputs."""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50

from .initialization import weights_init_classifier, weights_init_kaiming


class TemporalSaliencyBoosting(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.update = nn.BatchNorm2d(channels)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)

    def forward(self, features):
        # features: [B, T, C, H, W], C = 512.
        batch, time, channels, height, width = features.shape
        query = F.normalize(features.mean(dim=(-2, -1)), dim=-1)  # [B, T, C]
        patches = F.avg_pool2d(features.flatten(0, 1), 2, stride=1, padding=1)  # [B*T, C, H+1, W+1]
        patches = patches[:, :, :height, :width].reshape(batch, time, channels, -1)  # [B, T, C, H*W]
        keys = F.normalize(patches, dim=2)  # [B, T, C, H*W]
        scores = 5 * torch.einsum('btc,bscn->btsn', query, keys)  # [B, T, T, H*W]
        self_frame = torch.eye(time, dtype=torch.bool, device=features.device)  # [T, T]
        weights = scores.masked_fill(self_frame[None, :, :, None], -torch.inf)  # [B, T, T, H*W]
        weights = weights.flatten(2).softmax(dim=-1)  # [B, T, T*H*W]
        values = features.permute(0, 1, 3, 4, 2).reshape(batch, -1, channels)  # [B, T*H*W, C]
        context = (weights @ values).reshape(batch * time, channels, 1, 1)  # [B*T, C, 1, 1]
        return features + self.update(context).reshape(batch, time, channels, 1, 1)  # [B, T, C, H, W]


class TemporalSaliencyErasing(nn.Module):
    def __init__(self, final_stage):
        super().__init__()
        self.shared = nn.Sequential(final_stage[0], final_stage[1])
        self.learners = nn.ModuleList([final_stage[2], deepcopy(final_stage[2])])
        self.reduce = nn.Conv2d(2048, 1024, 1, bias=False)
        self.update = nn.BatchNorm2d(1024)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)

    def erase(self, features, relevance, keep):
        # features: [N, 1024, H, W]; relevance and keep: [N, H, W].
        weights = relevance.masked_fill(~keep, -torch.inf).flatten(1).softmax(dim=1)  # [N, H*W]
        context = (features.flatten(2) @ weights.unsqueeze(-1)).unsqueeze(-1)  # [N, 1024, 1, 1]
        return features * keep.unsqueeze(1) + self.update(context)  # [N, 1024, H, W]

    def forward(self, first, second):
        # first and second: [N, 1024, H, W], where N is the number of frame pairs.
        uniform = first.new_zeros((first.size(0), *first.shape[-2:]))  # [N, H, W]
        first = self.learners[0](self.shared(self.erase(first, uniform, uniform == 0)))  # [N, 2048, H, W]
        guide = self.reduce(first.detach().mean(dim=(-2, -1), keepdim=True))  # [N, 1024, 1, 1]
        relevance = (second * guide).sum(dim=1) / math.sqrt(second.size(1))  # [N, H, W]
        height, width = relevance.shape[-2:]
        block_h, block_w = min(3, height), min(8, width)
        windows = F.avg_pool2d(relevance.unsqueeze(1), (block_h, block_w), stride=1)  # [N, 1, H-block_h+1, W-block_w+1]
        start = windows.flatten(1).argmax(dim=1)  # [N]
        top = (start // windows.size(-1))[:, None, None]  # [N, 1, 1]
        left = (start % windows.size(-1))[:, None, None]  # [N, 1, 1]
        rows = torch.arange(height, device=second.device)[None, :, None]  # [1, H, 1]
        cols = torch.arange(width, device=second.device)[None, None, :]  # [1, 1, W]
        keep = ~((rows >= top) & (rows < top + block_h) & (cols >= left) & (cols < left + block_w))  # [N, H, W]
        # Keep the gate defined for resolutions where the erase window covers the entire map.
        keep = keep | ~keep.flatten(1).any(dim=1)[:, None, None]  # [N, H, W]
        second = self.learners[1](self.shared(self.erase(second, relevance, keep)))  # [N, 2048, H, W]
        return first.amax(dim=(-2, -1)), second.amax(dim=(-2, -1))  # Each [N, 2048]


class TCLNet(nn.Module):
    def __init__(self, num_classes, seq_len, pretrained=True):
        super().__init__()
        if seq_len < 2 or seq_len % 2:
            raise ValueError('TCLNet requires an even sequence length of at least two')
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        backbone.layer4[0].conv2.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu,
                                  backbone.maxpool, backbone.layer1, backbone.layer2)
        self.tsb = TemporalSaliencyBoosting(512)
        self.stage3 = backbone.layer3
        self.tse = TemporalSaliencyErasing(backbone.layer4)
        self.necks = nn.ModuleList([nn.BatchNorm1d(2048) for _ in range(2)])
        self.classifier = nn.ModuleList([nn.Linear(2048, num_classes) for _ in range(2)])
        self.necks.apply(weights_init_kaiming)
        self.classifier.apply(weights_init_classifier)

    def forward(self, clips):
        # clips: [B, 3, T, input height, input width].
        batch, _, time, _, _ = clips.shape
        features = self.stem(clips.transpose(1, 2).flatten(0, 1))  # [B*T, 512, 32, 16] at input 256x128
        features = self.tsb(features.unflatten(0, (batch, time)))  # [B, T, 512, 32, 16]
        features = self.stage3(features.flatten(0, 1))  # [B*T, 1024, 16, 8]
        pairs = features.unflatten(0, (-1, 2))  # [B*T/2, 2, 1024, 16, 8]
        first, second = self.tse(pairs[:, 0], pairs[:, 1])  # Each [B*T/2, 2048]
        # Each branch: [B, 2048, T/2].
        branches = [branch.unflatten(0, (batch, time // 2)).transpose(1, 2)
                    for branch in (first, second)]
        # Previous path: average the time dimension inside the model for both modes.
        # first_feature = self.necks[0](branches[0].mean(dim=-1))  # [B, 2048]
        # second_feature = self.necks[1](branches[1].mean(dim=-1))  # [B, 2048]
        # embedding = torch.cat((first_feature, second_feature), dim=1)  # [B, 4096]
        # if not self.training:
        #     return embedding.unsqueeze(-1)  # [B, 4096, 1]

        if not self.training:
            first_frames = self.necks[0](branches[0])  # [B, 2048, T/2]
            second_frames = self.necks[1](branches[1])  # [B, 2048, T/2]
            return torch.cat((first_frames, second_frames), dim=1)  # [B, 4096, T/2]

        first_feature = self.necks[0](branches[0].mean(dim=-1))  # [B, 2048]
        second_feature = self.necks[1](branches[1].mean(dim=-1))  # [B, 2048]
        embedding = torch.cat((first_feature, second_feature), dim=1)  # [B, 4096]
        first_logits = self.classifier[0](first_feature)  # [B, num_classes]
        second_logits = self.classifier[1](second_feature)  # [B, num_classes]
        return first_logits, second_logits, embedding
