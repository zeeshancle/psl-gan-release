# coding: utf-8
import torch
from helpers import getSkeletalModelStructure

def ID(trg):
    NUM_JOINTS = 178  # ✅ You now have 178 joints

    # Reshape to [batch, time, 178, 3]
    trg_reshaped = trg.view(trg.shape[0], trg.shape[1], NUM_JOINTS, 3)

    # Split across joint dimension: list of tensors each [batch, time, 1, 3]
    trg_list = trg_reshaped.split(1, dim=2)
    trg_list_squeeze = [j.squeeze(dim=2) for j in trg_list]  # → list of [B, T, 3]

    # Skeleton bone connections (must match new joint layout!)
    skeletons = getSkeletalModelStructure()  # list of (i, j) connections
    # print(f"✅ ID.py: {len(skeletons)} bones → trg_super.shape: {trg.shape[0]}, {trg.shape[1]}, {len(skeletons) * 7}")
    trg_reshaped_list = []
    for i, j in skeletons:
        bone_vec = trg_list_squeeze[i] - trg_list_squeeze[j]
        bone_len = torch.norm(bone_vec, p=2, dim=2, keepdim=True)  # [B, T, 1]
        bone_dir = bone_vec / (bone_len + torch.finfo(bone_len.dtype).tiny)  # [B, T, 3]
        concat = torch.cat((trg_list_squeeze[j], bone_len, bone_dir), dim=2)  # [B, T, 5]
        trg_reshaped_list.append(concat)

    # Stack along new dim, then reshape → [B, T, num_bones * 5]
    trg_super = torch.stack(trg_reshaped_list, dim=-1).reshape(trg.shape[0], trg.shape[1], -1)



    return trg_super
