from typing import *
import torch
import torch.nn as nn
from ...modules.utils import convert_module_to_f16, convert_module_to_f32
from ...modules import sparse as sp
from ...modules.transformer import AbsolutePositionEmbedder
from ...modules.sparse.transformer import SparseTransformerBlock, SparseTransformerCrossLevelBlock
from earthcrafter.modules.fvdb_blocks import SparseDownResBlock, SparseUpResBlock, sp_to_vdb


def hier_block_attn_config(num_blocks, attn_mode, window_size):
    """
    Return the attention configuration of the model.
    """
    for i in range(num_blocks):
        if attn_mode == "shift_window":
            yield "serialized", window_size, 0, (16 * (i % 2),) * 3, sp.SerializeMode.Z_ORDER
        elif attn_mode == "shift_sequence":
            yield "serialized", window_size, window_size // 2 * (i % 2), (0, 0, 0), sp.SerializeMode.Z_ORDER
        elif attn_mode == "shift_order":
            yield "serialized", window_size, 0, (0, 0, 0), sp.SerializeModes[i % 4]
        elif attn_mode == "full":
            yield "full", None, None, None, None
        elif attn_mode == "swin":
            yield "windowed", window_size, None, window_size // 2 * (i % 2), None


class HierSparseCrossTransformerBase(nn.Module):
    """
    Sparse Transformer without output layers.
    Serve as the base class for encoder and decoder.
    """
    def __init__(
        self,
        in_channels: int,
        sample_type: str,
        cross_channels: int = 256,
        num_blocks: list = [2, 4, 6],
        model_channels: list = [384, 512, 1024],
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        num_struct_group: Optional[int] = 32,
        positional_channel: Optional[int] = 48,
        mlp_ratio: float = 4.0,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "full",
        window_size: Optional[int] = None,
        pe_mode: Literal["ape", "rope"] = "ape",
        pooling_type: Literal["max", "conv"] = "max",
        upsample_type: Literal["nearest", "conv"] = "nearest",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        add_struct_attn: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.sample_type = sample_type
        self.num_blocks = num_blocks
        self.window_size = window_size
        self.add_struct_attn = add_struct_attn
        self.pooling_type = pooling_type
        self.positional_channel = positional_channel

        self.mlp_ratio = mlp_ratio
        self.attn_mode = attn_mode
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.qk_rms_norm = qk_rms_norm
        self.dtype = torch.bfloat16 if use_fp16 else torch.float32

        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(model_channels[0])

        if self.pe_mode == "cat_ape":
            self.pos_embedder = AbsolutePositionEmbedder(self.positional_channel)
            self.input_layer = sp.SparseLinear(in_channels + self.positional_channel, model_channels[0])
        elif self.pe_mode == "onlyape":
            self.pos_embedder = AbsolutePositionEmbedder(self.positional_channel)
            self.input_layer = sp.SparseLinear(self.positional_channel, model_channels[0])
        else:
            self.input_layer = sp.SparseLinear(in_channels, model_channels[0])

        self.trans_block_dict = nn.ModuleDict()
        self.sample_block_dict = nn.ModuleDict()
        self.cross_block_dict = nn.ModuleDict()

        self.level_num = len(num_blocks)
        for cur_level_idx in range(self.level_num):
            cur_in_channel = model_channels[cur_level_idx]
            cur_num_heads = num_heads or cur_in_channel // num_head_channels
            cur_block_num = self.num_blocks[cur_level_idx]
            cur_block_idx = 0
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in hier_block_attn_config(cur_block_num, self.attn_mode, self.window_size):
                cur_block = SparseTransformerBlock(
                    cur_in_channel,
                    num_heads=cur_num_heads,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode=attn_mode,
                    window_size=window_size,
                    shift_sequence=shift_sequence,
                    shift_window=shift_window,
                    serialize_mode=serialize_mode,
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    qk_rms_norm=self.qk_rms_norm,
                )
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                self.trans_block_dict[cur_block_key] = cur_block

                if cur_level_idx == (self.level_num - 1) and cur_block_idx > 0 and cur_block_idx % 2 == 0:
                    cur_block = SparseTransformerCrossLevelBlock(
                        down_channels=model_channels[-1],
                        high_channels=model_channels[0],
                        channels=cross_channels,
                        num_heads=cur_num_heads,
                        mlp_ratio=self.mlp_ratio,
                        attn_mode=attn_mode,
                        window_size=window_size,
                        shift_sequence=shift_sequence,
                        shift_window=shift_window,
                        serialize_mode=serialize_mode,
                        use_checkpoint=self.use_checkpoint,
                        use_rope=(pe_mode == "rope"),
                        qk_rms_norm=self.qk_rms_norm,
                    )
                    cur_block_key = 'cross{}_block{}'.format(cur_level_idx, cur_block_idx)
                    self.cross_block_dict[cur_block_key] = cur_block
                cur_block_idx += 1

            do_sample = False
            if cur_level_idx < self.level_num - 1:
                if self.sample_type == 'down':
                    cur_sample_block = SparseDownResBlock(cur_in_channel, model_channels[cur_level_idx + 1],
                                                          num_groups=num_struct_group,
                                                          pooling_type=pooling_type,
                                                          weight_type=self.dtype)
                    cur_start_idx = cur_level_idx
                    cur_end_idx = cur_level_idx + 1
                    cur_sample_key = '{}_sample-{}to{}'.format(self.sample_type, cur_start_idx, cur_end_idx)
                elif self.sample_type == 'up':
                    cur_sample_block = SparseUpResBlock(cur_in_channel, model_channels[cur_level_idx + 1], num_groups=num_struct_group,
                                                        add_struct_attn=self.add_struct_attn, upsample_type=upsample_type, weight_type=self.dtype)
                    cur_start_idx = self.level_num - cur_level_idx - 1
                    cur_end_idx = cur_start_idx - 1
                    cur_sample_key = '{}_sample-{}to{}'.format(self.sample_type, cur_start_idx, cur_end_idx)
                else:
                    assert False, 'Unsupport sample type:{}, Only support: down or up'.format(self.sample_type)

                self.sample_block_dict[cur_sample_key] = cur_sample_block
                do_sample = True

            print('[HierSparseTransformer]Sample type:{}   LayerIdx:{}   DoSample:{}   InChannels:{}   BlockNum:{}'.format(self.sample_type, cur_level_idx, do_sample, cur_in_channel, cur_block_num))

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.trans_block_dict.apply(convert_module_to_f16)
        self.sample_block_dict.apply(convert_module_to_f16)
        self.input_layer.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.trans_block_dict.apply(convert_module_to_f32)
        self.sample_block_dict.apply(convert_module_to_f32)
        self.input_layer.apply(convert_module_to_f32)

    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

    def forward_down(self, input_sp_feat, voxel_lens):
        result_dict = {}

        sp_feat = input_sp_feat

        level_0_feats = []
        level_feat_idx = 0
        for cur_level_idx in range(self.level_num):

            for cur_block_idx in range(self.num_blocks[cur_level_idx]):
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.trans_block_dict[cur_block_key](sp_feat)

                if cur_level_idx == 0:
                    if cur_block_idx > 0 and cur_block_idx % 2 == 0:
                        level_0_feats.append(sp_feat)

                if cur_level_idx == (self.level_num - 1):
                    if cur_block_idx > 0 and cur_block_idx % 2 == 0:
                        cur_block_key = 'cross{}_block{}'.format(cur_level_idx, cur_block_idx)
                        sp_feat = self.cross_block_dict[cur_block_key](sp_feat, level_0_feats[level_feat_idx],  voxel_lens[-1], voxel_lens[0])
                        level_feat_idx += 1

            if cur_level_idx < self.level_num - 1:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx + 1
                cur_sample_key = '{}_sample-{}to{}'.format(self.sample_type, cur_start_idx, cur_end_idx)

                sp_feat, vdb_src_struct_grid, voxel_sizes, origins = self.sample_block_dict[cur_sample_key](sp_feat, voxel_lens[cur_start_idx])

                result_dict['vdb_struct_grid_{}'.format(cur_start_idx)] = vdb_src_struct_grid

                # print('Down SampleFrom:{} to {}  voxel_sizes:{}    origins:{}'.format(cur_start_idx, cur_end_idx, voxel_sizes, origins))
        # if self.training:
        #     base_grid = sp_to_vdb(input_sp_feat, voxel_lens[0], only_grid=True)
        #     result_dict['vdb_struct_grid_{}'.format(0)] = base_grid

        result_dict['feat'] = sp_feat
        return result_dict

    def forward_upsample(self, input_sp_feat, voxel_lens, gt_grid_dict=None):

        result_dict = {}
        sp_feat = input_sp_feat
        for cur_level_idx in range(self.level_num):

            for cur_block_idx in range(self.num_blocks[cur_level_idx]):
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.trans_block_dict[cur_block_key](sp_feat)

            if cur_level_idx < self.level_num - 1:
                cur_start_idx = self.level_num - cur_level_idx - 1
                cur_end_idx = cur_start_idx - 1
                cur_sample_key = '{}_sample-{}to{}'.format(self.sample_type, cur_start_idx, cur_end_idx)

                sp_feat, vdb_struct_feat, voxel_sizes, origins = self.sample_block_dict[cur_sample_key](sp_feat,
                                                                                                        input_level_voxel_len=voxel_lens[cur_start_idx],
                                                                                                        up_level_idx=cur_end_idx,
                                                                                                        gt_grid_dict=gt_grid_dict)
                result_dict['vdb_struct_{}'.format(cur_end_idx)] = vdb_struct_feat
                # result_dict['grid_{}'.format(cur_level_idx)] = struct_grid, as vdb_struct_feat already contained the struct_grid
                # print('Up SampleFrom:{} to {}  voxel_sizes:{}    origins:{}'.format(cur_start_idx, cur_end_idx, voxel_sizes, origins))

        result_dict['feat'] = sp_feat
        return result_dict

    def forward(self, x: sp.SparseTensor, voxel_lens, gt_grid_dict=None) -> sp.SparseTensor:
        if self.pe_mode == "ape":
            h = self.input_layer(x)
            h = h + self.pos_embedder(x.coords[:, 1:])
        elif self.pe_mode == "cat_ape":
            pe_feat = self.pos_embedder(x.coords[:, 1:])
            src_feat = x.feats
            src_feat = torch.cat([pe_feat, src_feat], dim=1)
            x = sp.SparseTensor(feats=src_feat, coords=x.coords)
            h = self.input_layer(x)
        elif self.pe_mode == "onlyape":
            pe_feat = self.pos_embedder(x.coords[:, 1:])
            x = sp.SparseTensor(feats=pe_feat, coords=x.coords)
            h = self.input_layer(x)
        else:
            h = self.input_layer(x)

        h = h.type(x.feats.dtype)
        if self.sample_type == 'down':
            result_dict = self.forward_down(h, voxel_lens)
        else:
            result_dict = self.forward_upsample(h, voxel_lens, gt_grid_dict=gt_grid_dict)

        return result_dict
