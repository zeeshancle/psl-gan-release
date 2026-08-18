# coding: utf-8
import torch
import torch.nn as nn
from helpers import getSkeletalModelStructure

class Loss(nn.Module):
    def __init__(self, cfg, target_pad=0.0):
        super(Loss, self).__init__()

        self.loss = cfg["training"]["loss"].lower()
        self.bone_loss = cfg["training"]["bone_loss"].lower()

        if self.loss == "l1":
            self.criterion = nn.L1Loss()
        elif self.loss == "mse":
            self.criterion = nn.MSELoss()
        else:
            print("Loss not found - revert to default L1 loss")
            self.criterion = nn.L1Loss()

        if self.bone_loss == "l1":
            self.criterion_bone = nn.L1Loss()
        elif self.bone_loss == "mse":
            self.criterion_bone = nn.MSELoss()
        else:
            print("Loss not found - revert to default MSE loss")
            self.criterion_bone = nn.MSELoss()

        model_cfg = cfg["model"]
        self.target_pad = target_pad
        self.loss_scale = model_cfg.get("loss_scale", 1.0)

        self.num_joints = 178
        self.coord_dim = 3
        self.total_dim = self.num_joints * self.coord_dim  # = 534

    def forward(self, preds, targets):
        loss_mask = (targets != self.target_pad)

        preds_masked = preds * loss_mask
        targets_masked = targets * loss_mask

        preds_len, preds_dir = get_length_direct(preds_masked, self.num_joints)
        targets_len, targets_dir = get_length_direct(targets_masked, self.num_joints)

        preds_len = preds_len * loss_mask[:, :, :self.num_joints]
        targets_len = targets_len * loss_mask[:, :, :self.num_joints]
        preds_dir = preds_dir * loss_mask[:, :, :self.total_dim]
        targets_dir = targets_dir * loss_mask[:, :, :self.total_dim]

        loss = self.criterion(preds_masked, targets_masked) + \
               0.1 * self.criterion_bone(preds_dir, targets_dir)

        if self.loss_scale != 1.0:
            loss = loss * self.loss_scale

        return loss


def get_length_direct(trg, num_joints=178):
    """
    Extract bone length and direction from joint coordinates.

    :param trg: [batch, time, num_joints * 3]
    :param num_joints: number of joints (default 178)
    """
    trg_reshaped = trg.view(trg.shape[0], trg.shape[1], num_joints, 3)
    trg_list = trg_reshaped.split(1, dim=2)
    trg_list_squeeze = [t.squeeze(dim=2) for t in trg_list]

    skeletons = getSkeletalModelStructure()
    length, direct = [], []

    for i, j in skeletons:
        vec = trg_list_squeeze[i] - trg_list_squeeze[j]
        bone_len = torch.norm(vec, p=2, dim=2, keepdim=True)
        bone_dir = vec / (bone_len + torch.finfo(bone_len.dtype).tiny)
        length.append(bone_len)
        direct.append(bone_dir)

    lengths = torch.stack(length, dim=-1).squeeze()
    directs = torch.stack(direct, dim=2).view(trg.shape[0], trg.shape[1], -1)

    return lengths, directs
