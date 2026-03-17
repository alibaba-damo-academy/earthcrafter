from typing import *
import torch
import torch.nn as nn
from ...modules.utils import convert_module_to_f16, convert_module_to_f32
from ...modules import sparse as sp
from ...modules.transformer import AbsolutePositionEmbedder
from ...modules.sparse.transformer import SparseTransformerBlock, SparseTransformerCrossLevelBlock

from earthcrafter.modules.fvdb_blocks import SparseDownResBlock, SparseUpResBlock, DenseSparseUpResBlock, sp_to_vdb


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


class HierStructSparseTransformerBase(nn.Module):
    """
    Sparse Transformer without output layers.
    Serve as the base class for encoder and decoder.
    """
    def __init__(
        self,
        in_channels: int,
        sample_type: str,
        extra_input_channels: int = -1,
        cross_channels: int = 64,
        num_blocks: list = [4, 4, 4],
        num_dense_blocks: list = [2, 2, 2],
        num_sparse_blocks: list = [2, 2, 2],
        model_channels: list = [64, 256, 512],
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 16,
        num_group: Optional[int] = 32,
        positional_channel: Optional[int] = 64,
        add_position_channels: Optional[int] = -1,
        conv_down_residual_stride: int = -1,
        conv_up_residual_stride: int = -1,
        mlp_ratio: float = 4.0,
        pe_scale: float = 2.0,
        attn_modes: List[str] = ["swin", "swin", "swin", "swin"],
        window_size: Optional[int] = None,
        pe_mode: Literal["ape", "rope"] = "ape",
        pooling_type: Literal["max", "conv"] = "max",
        upsample_type: Literal["nearest", "conv"] = "nearest",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        add_struct_attn: bool = True,
        inference: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.sample_type = sample_type
        self.num_blocks = num_blocks
        self.num_dense_blocks = num_dense_blocks
        self.num_sparse_blocks = num_sparse_blocks
        self.window_size = window_size
        self.add_struct_attn = add_struct_attn
        self.pooling_type = pooling_type
        self.positional_channel = positional_channel
        self.cross_channels = cross_channels
        self.extra_input_channels = extra_input_channels

        self.mlp_ratio = mlp_ratio
        self.attn_modes = attn_modes
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.qk_rms_norm = qk_rms_norm
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.inference = inference
        self.level_num = len(model_channels)

        self.sample_block_dict = nn.ModuleDict()
        if self.sample_type == 'down':
            self.trans_block_dict = nn.ModuleDict()
            self.pos_embedder = AbsolutePositionEmbedder(self.positional_channel, pe_scale=pe_scale)

            if self.extra_input_channels > 0:
                in_channel = self.extra_input_channels + self.positional_channel
            else:
                in_channel = self.positional_channel

            self.input_layer = sp.SparseLinear(in_channel, model_channels[0])
            self.build_down_net(model_channels, num_heads, num_head_channels,
                                pe_mode=pe_mode,
                                pooling_type=pooling_type, cross_channels=cross_channels,
                                conv_residual_stride=conv_down_residual_stride)
        else:
            self.pos_embedder = None
            self.input_layer = sp.SparseLinear(self.in_channels, model_channels[0])
            self.build_up_net(model_channels, num_heads, num_head_channels,
                              pe_mode=pe_mode, num_group=num_group,
                              upsample_type=upsample_type, cross_channels=cross_channels,
                              add_position_channels=add_position_channels,
                              conv_residual_stride=conv_up_residual_stride)

    def build_down_net(self, model_channels, num_heads, num_head_channels, pe_mode, pooling_type,
                       cross_channels=-1, cross_num=2, conv_residual_stride=-1):
        if cross_channels > 0:
            self.cross_block_dict = nn.ModuleDict()
        else:
            self.cross_block_dict = None

        for cur_level_idx in range(self.level_num):
            cur_in_channel = model_channels[cur_level_idx]
            cur_num_heads = num_heads or cur_in_channel // num_head_channels
            cur_block_num = self.num_blocks[cur_level_idx]

            cur_block_idx = 0
            cur_cross_idx = 0
            # "windowed", window_size, None, window_size // 2 * (i % 2), None
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in hier_block_attn_config(
                    cur_block_num, self.attn_modes[cur_level_idx], self.window_size):

                use_conv_residual = False
                if conv_residual_stride > 0 and (cur_block_idx + 1) % conv_residual_stride == 0:
                    use_conv_residual = True
                    print('[HierStructSparseTransformerBase] encoder block_idx:{}  use_conv_residual:{}'.format(cur_block_idx, use_conv_residual))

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
                    use_conv_residual=use_conv_residual,
                )
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                self.trans_block_dict[cur_block_key] = cur_block

                # cross part: level0, 1, 2, 3; 0-2 do cross-attn
                if self.cross_channels > 0 and cur_level_idx == (self.level_num - 2) and \
                        cur_block_idx % 2 == 1 and cur_cross_idx < cross_num:
                    cross_window_size = int(window_size * 1.5 + 0.5)
                    cross_shift_window = cross_window_size // 2 * (cur_cross_idx % 2)
                    cur_block = SparseTransformerCrossLevelBlock(
                        down_channels=model_channels[self.level_num - 2],
                        high_channels=model_channels[0],
                        channels=cross_channels,
                        cross_direction='down',
                        num_heads=cur_num_heads,
                        mlp_ratio=self.mlp_ratio,
                        attn_mode=attn_mode,
                        window_size=cross_window_size,
                        shift_sequence=None,
                        shift_window=cross_shift_window,
                        serialize_mode=None,
                        use_checkpoint=self.use_checkpoint,
                        use_rope=(pe_mode == "rope"),
                        qk_rms_norm=self.qk_rms_norm,
                    )
                    cur_block_key = 'cross{}_block{}'.format(cur_level_idx, cur_cross_idx)
                    self.cross_block_dict[cur_block_key] = cur_block
                    cur_cross_idx += 1

                cur_block_idx += 1

            do_sample = False
            if cur_level_idx > 0:
                cur_sample_block = SparseDownResBlock(model_channels[cur_level_idx - 1], cur_in_channel,
                                                      pooling_type=pooling_type)
                cur_start_idx = cur_level_idx - 1
                cur_end_idx = cur_level_idx
                cur_sample_key = '{}_sample-{}to{}'.format(self.sample_type, cur_start_idx, cur_end_idx)
                self.sample_block_dict[cur_sample_key] = cur_sample_block
                do_sample = True

            print(
                '[build_down_net]Sample type:{}   LayerIdx:{}   DoSample:{}   InChannels:{}   BlockNum:{}'.format(
                    self.sample_type, cur_level_idx, do_sample, cur_in_channel, cur_block_num))

    def build_up_net(self, model_channels, num_heads, num_head_channels, pe_mode, num_group, upsample_type,
                     cross_channels=-1, cross_num=2, add_position_channels=-1, conv_residual_stride=-1):

        self.trans_dense_block_dict = nn.ModuleDict()
        self.trans_sparse_block_dict = nn.ModuleDict()
        if cross_channels > 0:
            self.cross_block_dict = nn.ModuleDict()
        else:
            self.cross_block_dict = None

        for cur_level_idx in range(self.level_num):  # model_channels already reversed, [1024, 512, 256, 128]
            cur_in_channel = model_channels[cur_level_idx]  # reverse order to encoder
            cur_num_heads = num_heads or cur_in_channel // num_head_channels
            cur_dense_block_num = self.num_dense_blocks[cur_level_idx]

            if cur_level_idx > 0:  # skip dense block at top_level (level_max)
                cur_cross_idx = 0
                cur_dense_block_idx = 0
                for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in hier_block_attn_config(
                        cur_dense_block_num, self.attn_modes[cur_level_idx], self.window_size):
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
                    cur_block_key = 'trans{}_denseblock{}'.format(cur_level_idx, cur_dense_block_idx)
                    self.trans_dense_block_dict[cur_block_key] = cur_block

                    # cross part: level0, 1, 2, 3; 0-2 do cross-attn, corresponding idxs are: 3, 2, 1, 0
                    if self.cross_channels > 0 and cur_level_idx == (self.level_num - 1) and \
                            cur_dense_block_idx % 2 == 1 and cur_cross_idx < cross_num:
                        cross_window_size = int(window_size * 1.5 + 0.5)
                        cross_shift_window = cross_window_size // 2 * (cur_dense_block_idx % 2)
                        cur_block = SparseTransformerCrossLevelBlock(
                            down_channels=model_channels[1],
                            high_channels=model_channels[self.level_num - 1],
                            channels=cross_channels,
                            cross_direction='up',
                            num_heads=cur_num_heads,
                            mlp_ratio=self.mlp_ratio,
                            attn_mode=attn_mode,
                            window_size=cross_window_size,
                            shift_sequence=None,
                            shift_window=cross_shift_window,
                            serialize_mode=None,
                            use_checkpoint=self.use_checkpoint,
                            use_rope=(pe_mode == "rope"),
                            qk_rms_norm=self.qk_rms_norm,
                        )
                        cur_block_key = 'cross{}_block{}'.format(cur_level_idx, cur_cross_idx)
                        self.cross_block_dict[cur_block_key] = cur_block
                        cur_cross_idx += 1

                    cur_dense_block_idx += 1
            else:  # level_top only sparse tensor
                cur_dense_block_num = 0

            if cur_level_idx < self.level_num - 1:  # skip sparse at bottom_level (level_0)
                cur_sparse_block_idx = 0
                cur_sparse_block_num = self.num_sparse_blocks[cur_level_idx]
                for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in hier_block_attn_config(
                        cur_sparse_block_num, self.attn_modes[cur_level_idx], self.window_size):

                    use_conv_residual = False
                    if conv_residual_stride > 0 and (cur_sparse_block_idx + 1) % conv_residual_stride == 0:
                        use_conv_residual = True
                        print('[HierStructSparseTransformerBase]Decoder block_idx:{}  use_conv_residual:{}'.format(
                            cur_sparse_block_idx, use_conv_residual))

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
                        use_conv_residual=use_conv_residual,
                    )
                    cur_block_key = 'trans{}_sparseblock{}'.format(cur_level_idx, cur_sparse_block_idx)
                    self.trans_sparse_block_dict[cur_block_key] = cur_block
                    cur_sparse_block_idx += 1
            else:
                cur_sparse_block_num = 0

            #down sample part
            do_sample = False
            if cur_level_idx > 0:  # execute up_sample at upper level
                cur_sample_block = DenseSparseUpResBlock(model_channels[cur_level_idx - 1], cur_in_channel,
                                                         num_groups=num_group, upsample_type=upsample_type,
                                                         add_position_channels=add_position_channels)
                cur_start_idx = self.level_num - cur_level_idx
                cur_end_idx = cur_start_idx - 1
                cur_sample_key = '{}_sample-{}to{}'.format(self.sample_type, cur_start_idx, cur_end_idx)
                self.sample_block_dict[cur_sample_key] = cur_sample_block

                do_sample = True

            print('[build_up_net]Sample type:{}   LayerIdx:{}   DoSample:{}   '
                  'InChannels:{}   DenseBlockNum:{}   SparseBlockNum:{}'.format(
                self.sample_type, cur_level_idx, do_sample, cur_in_channel,
                cur_dense_block_num, cur_sparse_block_num))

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

    def freeze_levels(self, level_idx=2):

        for name, param in self.input_layer.named_parameters():
            param.requires_grad = False

        # Freeze dense blocks below level_idx
        for name, param in self.trans_dense_block_dict.named_parameters():
            level = int(name.split('_')[0][5])  # Extract level number from block name
            if level < level_idx:
                param.requires_grad = False

        # Freeze sparse blocks below level_idx
        for name, param in self.trans_sparse_block_dict.named_parameters():
            level = int(name.split('_')[0][5])  # Extract level number from block name
            if level < level_idx:
                param.requires_grad = False

        # Freeze sample blocks below level_idx
        for name, param in self.sample_block_dict.named_parameters():
            # Extract level numbers from sample block name (e.g., 'up_sample-3to2')
            level_numbers = [int(x) for x in name.split('-')[1].split('to')]
            if max(level_numbers) < level_idx:
                param.requires_grad = False

        # Print status of parameters
        def print_trainable_params(module_dict, name):
            for k, v in module_dict.named_parameters():
                print(f"{name} - {k}: requires_grad = {v.requires_grad}")

        print("=== Parameter Training Status ===")
        print_trainable_params(self.input_layer, "{} Input Layers".format(self.sample_type))
        print_trainable_params(self.trans_dense_block_dict, "{} Dense Block".format(self.sample_type))
        print_trainable_params(self.trans_sparse_block_dict, "{} Sparse Block".format(self.sample_type))
        print_trainable_params(self.sample_block_dict, "{} Sample Block".format(self.sample_type))
        if self.cross_block_dict is not None:
            print_trainable_params(self.cross_block_dict, "{} Cross Block".format(self.sample_type))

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
        for cur_level_idx in range(self.level_num):

            level_cross_feat_idx = 0
            for cur_block_idx in range(self.num_blocks[cur_level_idx]):
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.trans_block_dict[cur_block_key](sp_feat)

                if self.cross_channels > 0:
                    if cur_level_idx == 0: #level 0 to append feat
                        if cur_block_idx > 0 and cur_block_idx % 2 == 1:
                            level_0_feats.append(sp_feat)

                    #first do self-level attn, then do cross-level attn
                    if cur_level_idx == (self.level_num - 2) and cur_block_idx % 2 == 1:
                        cur_block_key = 'cross{}_block{}'.format(cur_level_idx, level_cross_feat_idx)
                        if cur_block_key in self.cross_block_dict:
                            sp_feat = self.cross_block_dict[cur_block_key](sp_feat, level_0_feats[level_cross_feat_idx],
                                                                           voxel_lens[self.level_num - 2], voxel_lens[0])
                            level_cross_feat_idx += 1

                            # print('[forward_down]cross attn: level_idx:{}  level_cross_feat_idx:{} voxel_len_down:{}'.format(cur_level_idx, level_cross_feat_idx, voxel_lens[self.level_num - 2]))

            if cur_level_idx < self.level_num - 1:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx + 1
                cur_sample_key = '{}_sample-{}to{}'.format(self.sample_type, cur_start_idx, cur_end_idx)

                sp_feat, vdb_src_grid, voxel_sizes, origins = self.sample_block_dict[cur_sample_key](sp_feat, voxel_lens[cur_start_idx])

                result_dict['vdb_struct_grid_{}'.format(cur_start_idx)] = vdb_src_grid

                # print('Down SampleFrom:{} to {}  voxel_sizes:{}    origins:{}'.format(cur_start_idx, cur_end_idx, voxel_sizes, origins))

        # if self.training:
        #     base_grid = sp_to_vdb(input_sp_feat, voxel_lens[0], only_grid=True)
        #     result_dict['vdb_struct_grid_{}'.format(0)] = base_grid

        result_dict['feat'] = sp_feat
        return result_dict

    def forward_upsample(self, input_sp_feat, voxel_lens, gt_grid_dict=None):

        sp_feat = input_sp_feat
        result_dict = {}
        level_2_sparse_feats = [] #level:0,1,2,3
        for cur_level_idx in range(self.level_num):

            if cur_level_idx > 0: #up_sample + dense_blocks + up_filter + sparse_blocks
                cur_start_idx = self.level_num - cur_level_idx # 4 - cur_level_idx
                cur_end_idx = cur_start_idx - 1
                cur_sample_key = '{}_sample-{}to{}'.format(self.sample_type, cur_start_idx, cur_end_idx)

                sp_dense_feat = self.sample_block_dict[cur_sample_key].dense_up(sp_feat, input_level_voxel_len=voxel_lens[cur_start_idx])

                level_cross_feat_idx = 0
                for cur_block_idx in range(self.num_dense_blocks[cur_level_idx]):
                    cur_block_key = 'trans{}_denseblock{}'.format(cur_level_idx, cur_block_idx)
                    sp_dense_feat = self.trans_dense_block_dict[cur_block_key](sp_dense_feat)

                    #level0 do cross with level1
                    if self.cross_channels > 0 and cur_level_idx == (self.level_num - 1) and cur_block_idx % 2 == 1:
                        cur_block_key = 'cross{}_block{}'.format(cur_level_idx, level_cross_feat_idx)

                        if cur_block_key in self.cross_block_dict:
                            #down_data, up_data, down_size, up_size
                            sp_dense_feat = self.cross_block_dict[cur_block_key](level_2_sparse_feats[level_cross_feat_idx],
                                                                                 sp_dense_feat,
                                                                                 voxel_lens[self.level_num - 2],
                                                                                 voxel_lens[0])

                            # print('[forward_upsample]cross attn: level_idx:{}  level_cross_feat_idx:{} '
                            #       'voxel_len_down:{} voxel_len_up:{}'.format(cur_level_idx, level_cross_feat_idx,
                            #                                                  voxel_lens[self.level_num - 2],
                            #                                                  voxel_lens[0]))
                            level_cross_feat_idx += 1

                sp_feat, vdb_struct_feat, voxel_sizes, origins = self.sample_block_dict[cur_sample_key].dense_filter(
                    sp_dense_feat,
                    input_level_voxel_len=voxel_lens[cur_start_idx],
                    up_level_idx=cur_end_idx,
                    gt_grid_dict=gt_grid_dict)

                result_dict['vdb_struct_{}'.format(cur_end_idx)] = vdb_struct_feat

            if cur_level_idx < self.level_num - 1:
                for cur_block_idx in range(self.num_sparse_blocks[cur_level_idx]):
                    cur_block_key = 'trans{}_sparseblock{}'.format(cur_level_idx, cur_block_idx)
                    sp_feat = self.trans_sparse_block_dict[cur_block_key](sp_feat)

                    #keep level2 sparse (cur_level_idx is 1) feat for cross_attn
                    if self.cross_channels > 0 and cur_level_idx == 1 and cur_block_idx % 2 == 1:
                        level_2_sparse_feats.append(sp_feat)

        if self.inference:
            result_dict['feat'] = sp_feat
        return result_dict

    def forward(self, x: sp.SparseTensor, voxel_lens, gt_grid_dict=None) -> sp.SparseTensor:

        if self.sample_type == 'down':
            pe_feat = self.pos_embedder(x.coords[:, 1:]).to(x.feats.dtype)
            if self.extra_input_channels > 0:
                src_feat = x.feats
                pe_feat = torch.cat([pe_feat, src_feat], dim=1)

            x = sp.SparseTensor(feats=pe_feat, coords=x.coords)
            h = self.input_layer(x)
            result_dict = self.forward_down(h, voxel_lens)
        else:
            h = self.input_layer(x)
            result_dict = self.forward_upsample(h, voxel_lens, gt_grid_dict=gt_grid_dict)

        return result_dict
