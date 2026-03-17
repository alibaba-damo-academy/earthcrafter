# import sys
# sys.path.append('/root/dl/earthcrafter')
import torch.nn as nn
from ..modules import sparse as sp
import fvdb
import torch
from fvdb import JaggedTensor
from fvdb.nn import VDBTensor
from earthcrafter.modules import sparse as sp

FP16_MODULES = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
    nn.Linear,
    sp.SparseConv3d,
    sp.SparseInverseConv3d,
    sp.SparseLinear,
    fvdb.nn.modules.SparseConv3d,
    fvdb.nn.modules.GroupNorm,
)


def convert_module_to_f16(l):
    """
    Convert primitive modules to float16.
    """
    if isinstance(l, FP16_MODULES):
        for p in l.parameters():
            p.data = p.data.half()


def convert_module_to_f32(l):
    """
    Convert primitive modules to float32, undoing convert_module_to_f16().
    """
    if isinstance(l, FP16_MODULES):
        for p in l.parameters():
            p.data = p.data.float()


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def scale_module(module, scale):
    """
    Scale the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().mul_(scale)
    return module


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def sp_to_vdb_old(sp_data, voxel_len, only_grid=False, dtype=None):
    coords_idxs = JaggedTensor([sp_data.coords[:, 1:].long()])
    fvdb_voxel_sizes = [[voxel_len] * 3, ]
    fvdb_voxel_origins = [[voxel_len / 2] * 3, ]
    grid = fvdb.gridbatch_from_ijk(coords_idxs, voxel_sizes=fvdb_voxel_sizes, origins=fvdb_voxel_origins)
    if only_grid:
        return grid
    if dtype is None:
        vdb_data = VDBTensor(grid, grid.jagged_like(sp_data.feats))
    else:
        vdb_data = VDBTensor(grid, grid.jagged_like(sp_data.feats.to(dtype)))
    return vdb_data


def vdb_to_sp_old(input_vdb_tensor, dtype=None):
    assert input_vdb_tensor.grid_count == 1, 'Only support on grid to sp data, ie batch_size == 1'

    coords_idxs = input_vdb_tensor.grid.ijk.jdata
    if dtype is None:
        feats = input_vdb_tensor.data.jdata
    else:
        feats = input_vdb_tensor.data.jdata.to(dtype)

    batch_idx = torch.zeros((coords_idxs.shape[0], 1), dtype=coords_idxs.dtype, device=coords_idxs.device)
    coords_idxs = torch.cat([batch_idx, coords_idxs], dim=-1)

    sp_data = sp.SparseTensor(feats=feats, coords=coords_idxs)
    return sp_data


def vdb_to_sp2(input_jfeat, input_grid, dtype=None):
    assert input_grid.grid_count == 1, 'Only support on grid to sp data, ie batch_size == 1'

    coords_idxs = input_grid.ijk.jdata
    if dtype is None:
        feats = input_jfeat.jdata
    else:
        feats = input_jfeat.jdata.to(dtype)

    batch_idx = torch.zeros((coords_idxs.shape[0], 1), dtype=coords_idxs.dtype, device=coords_idxs.device)
    coords_idxs = torch.cat([batch_idx, coords_idxs], dim=-1)

    sp_data = sp.SparseTensor(feats=feats, coords=coords_idxs)
    return sp_data


def sp_to_vdb(sp_data, voxel_len, only_grid=False, voxel_origin=None, dtype=None, return_mapping=False):
    sp_layout = sp_data.layout  # slice list

    coords_idxs_list = []
    fvdb_voxel_sizes = []
    fvdb_voxel_origins = []
    for cur_idx_pair in sp_layout:
        cur_coords = sp_data.coords[cur_idx_pair, 1:]
        # print(cur_idx_pair, cur_coords.shape)
        coords_idxs_list.append(cur_coords)
        fvdb_voxel_sizes.append([voxel_len] * 3)
        if voxel_origin is None:
            fvdb_voxel_origins.append([voxel_len / 2] * 3)
        else:
            fvdb_voxel_origins.append([voxel_origin] * 3)

    coords_idxs = JaggedTensor(coords_idxs_list)
    grid = fvdb.gridbatch_from_ijk(coords_idxs, voxel_sizes=fvdb_voxel_sizes, origins=fvdb_voxel_origins)
    if only_grid:
        return grid

    new_feats = []
    mapping_list = []
    for cur_bidx, cur_idx_pair in enumerate(sp_layout):
        cur_sp_coords = coords_idxs_list[cur_bidx]
        cur_src_feat = sp_data.feats[cur_idx_pair, :]
        cur_sp_idx = grid[cur_bidx].ijk_to_index(cur_sp_coords).jdata
        cur_feats = cur_src_feat.clone()
        cur_feats[cur_sp_idx, :] = cur_src_feat
        # cur_feats = cur_src_feat
        new_feats.append(cur_feats)
        mapping_list.append(cur_sp_idx)

    new_feats = torch.cat(new_feats, dim=0)
    if dtype is None:
        vdb_data = VDBTensor(grid, grid.jagged_like(new_feats))
    else:
        vdb_data = VDBTensor(grid, grid.jagged_like(new_feats.to(dtype)))

    if return_mapping:
        return vdb_data, mapping_list
    return vdb_data


def vdb_to_sp(input_vdb_tensor, dtype=None):
    batch_idx = input_vdb_tensor.grid.jidx.reshape(-1, 1)
    coords_idxs = input_vdb_tensor.grid.ijk.jdata
    joffsets = input_vdb_tensor.joffsets
    assert batch_idx.shape[0] == coords_idxs.shape[0]
    # print('vdb_to_sp3', 'batch_idx:', batch_idx.shape, 'coords_idxs:', coords_idxs.shape, 'joffsets:', joffsets.shape)

    coords_idxs = torch.cat([batch_idx, coords_idxs], dim=-1)
    if dtype is None:
        feats = input_vdb_tensor.data.jdata
    else:
        feats = input_vdb_tensor.data.jdata.to(dtype)

    batch_size = joffsets.shape[0] - 1
    shape = (batch_size, feats.shape[1])
    layout_pairs = []
    for cur_bidx in range(batch_size):
        cur_pairs = slice(joffsets[cur_bidx].item(), joffsets[cur_bidx + 1].item())
        layout_pairs.append(cur_pairs)

    sp_data = sp.SparseTensor(feats=feats, coords=coords_idxs, shape=torch.Size(shape), layout=layout_pairs)
    return sp_data

def batch_vdb_ijk_to_idx(input_batch_query_grid, input_batch_src_grid):
    mapping_list = []
    for cur_bidx in range(input_batch_query_grid.grid_count):
        cur_q_grid = input_batch_query_grid[cur_bidx]
        cur_src_grid = input_batch_src_grid[cur_bidx]

        cur_match_idx = cur_src_grid.ijk_to_index(cur_q_grid.ijk.jdata).jdata
        mapping_list.append(cur_match_idx)

    return torch.cat(mapping_list, dim=0)

def build_ijk_index_mapping(input_sp_tensor):
    batch_size = input_sp_tensor.shape[0]

    mapping_list = []

    for cur_bidx in range(batch_size):
        cur_slice = input_sp_tensor.layout[cur_bidx]
        cur_xyz = input_sp_tensor.coords[cur_slice, 1:]  # Remove batch dimension
        cur_xyz_min = torch.min(cur_xyz, dim=0, keepdim=True)[0]
        cur_xyz_max = torch.max(cur_xyz, dim=0, keepdim=True)[0]
        cur_xyz_range = cur_xyz_max - cur_xyz_min + 1

        cur_yz_len = cur_xyz_range[0, 1] * cur_xyz_range[0, 2]
        cur_z_len = cur_xyz_range[0, 2]

        cur_mapping_len = cur_xyz_range[0, 0] * cur_xyz_range[0, 1] * cur_xyz_range[0, 2]
        cur_mapping_vec = torch.zeros((int(cur_mapping_len.item()),), dtype=torch.int32).to(cur_xyz.device) - 1

        cur_xyz_offset = cur_xyz - cur_xyz_min

        # Calculate linear indices
        cur_idxs = (cur_xyz_offset[:, 0] * cur_yz_len +
                    cur_xyz_offset[:, 1] * cur_z_len +
                    cur_xyz_offset[:, 2]).long()

        # Map voxel positions to their indices in the original array
        cur_mapping_vec[cur_idxs] = torch.arange(cur_xyz.shape[0],
                                                 dtype=torch.int32,
                                                 device=cur_xyz.device)

        cur_dict = {}
        cur_dict['offset'] = cur_xyz_min
        cur_dict['mapping_vec'] = cur_mapping_vec
        cur_dict['yz_len'] = cur_yz_len
        cur_dict['z_len'] = cur_z_len
        cur_dict['min'] = cur_xyz_min
        cur_dict['max'] = cur_xyz_max
        mapping_list.append(cur_dict)

    return mapping_list


def ijk_to_index(input_mapping_dict, input_ijk):
    min_limit = input_mapping_dict['min']
    max_limit = input_mapping_dict['max']
    yz_len = input_mapping_dict['yz_len']
    z_len = input_mapping_dict['z_len']

    offset = input_mapping_dict['offset']
    mapping_vec = input_mapping_dict['mapping_vec']

    invalid_maskx = torch.logical_or(input_ijk[:, 0] < min_limit[0, 0], input_ijk[:, 0] > max_limit[0, 0])
    invalid_masky = torch.logical_or(input_ijk[:, 1] < min_limit[0, 1], input_ijk[:, 1] > max_limit[0, 1])
    invalid_maskz = torch.logical_or(input_ijk[:, 2] < min_limit[0, 2], input_ijk[:, 2] > max_limit[0, 2])
    invalid_mask = torch.logical_or(invalid_maskx, invalid_masky)
    valid_mask = ~torch.logical_or(invalid_mask, invalid_maskz)

    index_vec = torch.zeros(input_ijk.shape[0], dtype=torch.int32).to(input_ijk.device) - 1

    valid_ijk = input_ijk[valid_mask]

    coords_offset = valid_ijk - offset
    coords_vec_idxs = coords_offset[:, 0] * yz_len + coords_offset[:, 1] * z_len + coords_offset[:, 2]
    src_idxs = mapping_vec[coords_vec_idxs]
    index_vec[valid_mask] = src_idxs
    return index_vec


def get_matching_idxs(input_mapping_list, input_tensor):
    match_idxs_list = []
    for cur_bidx, cur_mapping_dict in enumerate(input_mapping_list):
        cur_slice = input_tensor.layout[cur_bidx]
        cur_ijk = input_tensor.coords[cur_slice, 1:]
        cur_match_idxs = ijk_to_index(cur_mapping_dict, cur_ijk)
        match_idxs_list.append(cur_match_idxs)

    return torch.cat(match_idxs_list, dim=0)




if __name__ == '__main__':
    import numpy as np
    from fvdb.nn import VDBTensor, SparseConv3d, LeakyReLU, Sigmoid

    for i in range(10):
        batch_size = np.random.randint(1, 10)
        num_voxels_per_grid = [np.random.randint(3_000, 10_000) for _ in range(batch_size)]

        # A list of randomly generated 3D indices for each grid in our batch in the range [-512, 512]
        ijks = [torch.randint(-512, 512, (num_voxels_per_grid[i], 3), device="cuda") for i in range(batch_size)]
        grid_batch = fvdb.gridbatch_from_ijk(fvdb.JaggedTensor(ijks))

        # Some random features of 8 channels for each voxel in the grid
        features = grid_batch.jagged_like(torch.randn(grid_batch.total_voxels, 8, device=grid_batch.device))

        # Create a VDBTensor
        vdbtensor = fvdb.nn.VDBTensor(grid_batch, features)

        sp_tensor = vdb_to_sp(vdbtensor)

        assert torch.allclose(vdbtensor.data.jdata, sp_tensor.feats)

        vdbtensor2 = sp_to_vdb(sp_tensor, voxel_len=0.1)
        assert torch.allclose(vdbtensor2.data.jdata, sp_tensor.feats)

        assert torch.allclose(vdbtensor.data.jdata, vdbtensor2.data.jdata)

        print(vdbtensor.grid_batch[1])
