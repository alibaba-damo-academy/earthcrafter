from typing import *
import torch
import torch.nn as nn
from ...modules.utils import convert_module_to_f16, convert_module_to_f32
from ...modules import sparse as sp
from ...modules.transformer import AbsolutePositionEmbedder
from ...modules.sparse.transformer import SparseTransformerBlock
from earthcrafter.modules.fvdb_blocks import SparseDualUpResBlock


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


class HierDualDecoderSparseTransformerBase(nn.Module):
    """
    Sparse Transformer without output layers.
    Serve as the base class for encoder and decoder.
    """
    def __init__(
        self,
        in_channels: int,
        share_num_block: int = 2,
        share_channel: int = 1024,
        struct_num_blocks: list = [2, 2],
        struct_model_channels: list = [64, 32],
        tex_num_blocks: list = [2, 3, 4],
        tex_model_channels: list = [1024, 512, 384],
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        num_struct_group: Optional[int] = 4,
        mlp_ratio: float = 4.0,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "full",
        window_size: Optional[int] = None,
        pe_mode: Literal["ape", "rope"] = "ape",
        upsample_type: Literal["nearest", "conv"] = "nearest",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        add_struct_attn: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels

        self.struct_model_channels = struct_model_channels
        self.struct_num_blocks = struct_num_blocks

        self.share_num_block = share_num_block
        self.share_channel = share_channel

        self.tex_model_channels = tex_model_channels
        self.tex_num_blocks = tex_num_blocks

        self.window_size = window_size
        self.add_struct_attn = add_struct_attn

        self.mlp_ratio = mlp_ratio
        self.attn_mode = attn_mode
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.qk_rms_norm = qk_rms_norm
        self.dtype = torch.float16 if use_fp16 else torch.float32

        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(self.share_channel)

        self.input_layer = sp.SparseLinear(in_channels, self.share_channel)

        self.share_blocks = nn.ModuleList()
        for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in hier_block_attn_config(
                self.share_num_block, self.attn_mode, self.window_size):
            cur_num_heads = num_heads or self.share_channel // num_head_channels
            cur_block = SparseTransformerBlock(
                self.share_channel,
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
            self.share_blocks.append(cur_block)

        self.struct_block_dict = nn.ModuleDict()
        self.struct_sample_block_dict = nn.ModuleDict()
        self.struct_layer = sp.SparseLinear(self.share_channel, self.struct_model_channels[0])
        self.struct_level_num = len(self.struct_num_blocks)
        for cur_level_idx in range(self.struct_level_num):
            cur_in_channel = self.struct_model_channels[cur_level_idx]
            cur_num_heads = 2
            cur_block_num = self.struct_num_blocks[cur_level_idx]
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
                cur_block_key = 'struct{}_block{}'.format(cur_level_idx, cur_block_idx)
                self.struct_block_dict[cur_block_key] = cur_block
                cur_block_idx += 1

            if cur_level_idx < self.struct_level_num - 1:
                cut_out_channel = self.struct_model_channels[cur_level_idx + 1]
                cur_tex_in_channel = self.tex_model_channels[cur_level_idx]
                cur_tex_out_channel = self.tex_model_channels[cur_level_idx + 1]
            else:
                cut_out_channel = self.struct_model_channels[-1]
                cur_tex_in_channel = self.tex_model_channels[cur_level_idx]
                cur_tex_out_channel = self.tex_model_channels[cur_level_idx + 1]

            cur_sample_block = SparseDualUpResBlock(cur_in_channel, cut_out_channel, num_struct_groups=num_struct_group,
                                                    in_tex_channels=cur_tex_in_channel, out_tex_channels=cur_tex_out_channel,
                                                    upsample_type=upsample_type,
                                                    add_struct_attn=True, weight_type=self.dtype)
            cur_start_idx = self.struct_level_num - cur_level_idx
            cur_end_idx = cur_start_idx - 1
            cur_sample_key = 'struct_{}to{}'.format(cur_start_idx, cur_end_idx)

            self.struct_sample_block_dict[cur_sample_key] = cur_sample_block

            print('[HierDual Decoder Struct Branch]: LayerIdx:{}  InChannels:{}   BlockNum:{}'.format(cur_level_idx, cur_in_channel, cur_block_num))

        self.tex_block_dict = nn.ModuleDict()
        self.tex_sample_block_dict = nn.ModuleDict()
        self.tex_layer = sp.SparseLinear(self.share_channel, self.tex_model_channels[0])
        self.tex_level_num = len(self.tex_num_blocks)
        for cur_level_idx in range(self.tex_level_num):
            cur_in_channel = self.tex_model_channels[cur_level_idx]
            cur_num_heads = num_heads or cur_in_channel // num_head_channels
            cur_block_num = self.tex_num_blocks[cur_level_idx]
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
                cur_block_key = 'tex{}_block{}'.format(cur_level_idx, cur_block_idx)
                self.tex_block_dict[cur_block_key] = cur_block
                cur_block_idx += 1

            print('[HierDual Decoder Tex Branch]: LayerIdx:{}  InChannels:{}   BlockNum:{}'.format(cur_level_idx, cur_in_channel, cur_block_num))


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
        self.struct_block_dict.apply(convert_module_to_f16)
        self.tex_block_dict.apply(convert_module_to_f16)
        self.share_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.struct_block_dict.apply(convert_module_to_f32)
        self.tex_block_dict.apply(convert_module_to_f32)
        self.share_blocks.apply(convert_module_to_f32)

    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

    def forward_upsample(self, input_sp_feat, voxel_lens, gt_grid_dict=None):

        result_dict = {}
        sp_feat = input_sp_feat
        for cur_share_block in self.share_blocks:
            sp_feat = cur_share_block(sp_feat) #fp16

        # sp_feat = sp_feat.type(self.dtype)
        sp_struct_feat = self.struct_layer(sp_feat) #fp16
        for cur_level_idx in range(self.struct_level_num):

            for cur_block_idx in range(self.struct_num_blocks[cur_level_idx]):
                cur_block_key = 'struct{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_struct_feat = self.struct_block_dict[cur_block_key](sp_struct_feat)

            cur_start_idx = self.struct_level_num - cur_level_idx
            cur_end_idx = cur_start_idx - 1
            cur_sample_key = 'struct_{}to{}'.format(cur_start_idx, cur_end_idx)

            sp_struct_feat, vdb_struct_feat, struct_decision = self.struct_sample_block_dict[cur_sample_key].forward_struct(sp_struct_feat,
                                                                                                            input_level_voxel_len=voxel_lens[cur_start_idx],
                                                                                                            up_level_idx=cur_end_idx,
                                                                                                            gt_grid_dict=gt_grid_dict)
            result_dict['vdb_struct_{}'.format(cur_end_idx)] = vdb_struct_feat
            result_dict['vdb_struct_decision_{}'.format(cur_end_idx)] = struct_decision

        #tex upsample
        sp_feat = self.tex_layer(sp_feat) #fp16
        for cur_level_idx in range(self.tex_level_num):
            #swin block forward
            for cur_block_idx in range(self.tex_num_blocks[cur_level_idx]):
                cur_block_key = 'tex{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.tex_block_dict[cur_block_key](sp_feat)

            #upsample by struct_block
            if cur_level_idx < self.tex_level_num - 1:
                cur_start_idx = self.tex_level_num - cur_level_idx - 1
                cur_end_idx = cur_start_idx - 1

                cur_sample_key = 'struct_{}to{}'.format(cur_start_idx, cur_end_idx)

                cur_struct_decision = result_dict['vdb_struct_decision_{}'.format(cur_end_idx)]

                sp_feat, voxel_sizes, origins = self.struct_sample_block_dict[cur_sample_key].forward_tex(
                    sp_feat, cur_struct_decision, input_level_voxel_len=voxel_lens[cur_start_idx])

        result_dict['feat'] = sp_feat
        return result_dict

    def forward(self, x: sp.SparseTensor, voxel_lens, gt_grid_dict=None) -> sp.SparseTensor:
        h = self.input_layer(x)
        # if self.pe_mode == "ape":
        #     h = h + self.pos_embedder(x.coords[:, 1:])
        # h = h.type(self.dtype)

        result_dict = self.forward_upsample(h, voxel_lens, gt_grid_dict=gt_grid_dict)

        return result_dict
