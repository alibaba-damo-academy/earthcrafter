

import argparse
import logging
import os
from pycg import exp
import cv2
import copy
import json
import torch
import torch.optim as optim
import math
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import torch.distributed as dist
from torch.utils.data import WeightedRandomSampler
import accelerate
from accelerate import DistributedDataParallelKwargs, DeepSpeedPlugin
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from earthcrafter.utils.image_utils import watermark_mask
from diffusers.training_utils import EMAModel

from tqdm.auto import tqdm
from datetime import timedelta

from earthcrafter.models.sparse_vae import SparseFluxVAE
from earthcrafter.loss.sp_vae_loss import SpVaeLoss
from earthcrafter.dataloaders.sp_vae_loader2 import GSVAEDataset2 as GSVAEDataset
from earthcrafter.lr_schedule.lr_utils import WarmupIterLRScheduler
from earthcrafter.utils.general_utils import compute_params
from torch.utils.tensorboard import SummaryWriter
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def save_yaml(config, file_path):
    OmegaConf.save(config, file_path)


def get_rank():
    if not dist.is_available():
        return 0
    if not dist.is_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


# Define the Erosion Layer
class ErodeConvLayer(nn.Module):
    def __init__(self):
        super(ErodeConvLayer, self).__init__()
        # Define the 3x3 kernel with ones at the center and NSEW positions
        kernel = torch.tensor([[1, 1, 1],
                               [1, 1, 1],
                               [1, 1, 1]], dtype=torch.float32)
        # Reshape to (out_channels, in_channels, height, width)
        kernel = kernel.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 3, 3)

        # Initialize Conv2d with the kernel, no bias
        self.conv = nn.Conv2d(in_channels=1, out_channels=1,
                              kernel_size=3, padding=1, bias=False)
        # Assign the predefined kernel to the convolution layer
        self.conv.weight = nn.Parameter(kernel, requires_grad=False)

        self.valid_color = 0.003 * 5

    def forward(self, x, iters=4, down_scale=4):
        with torch.no_grad():
            x = x[..., 0:1]  # n,h,w,1
            x = x.permute(0, 3, 1, 2)

            x_shape = x.shape[2:]
            up_shape = (x_shape[0] * down_scale, x_shape[1] * down_scale)
            # print(torch.unique(x))
            # x = F.interpolate(x, size=down_shape, mode="bilinear")
            x = (x > self.valid_color).float()

            for i in range(iters):
                x = self.conv(x)
                # Threshold: If convolution result ==5, set to 1; else 0
                x = (x > 8.99).float()

            x = F.interpolate(x, size=up_shape, mode="bilinear")

        return x > 0.5


def gather_results(l1_loss, lipip, ssim, psnr, total_samples):
    t = torch.tensor([l1_loss, lipip, ssim, psnr, total_samples], dtype=torch.float64).cuda()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    l1_loss, lipip, ssim, psnr = t[0] / t[-1], t[1] / t[-1], t[2] / t[-1], t[3] / t[-1]
    # print('total_samples:{}  GatherSamples:{}'.format(total_samples, t[-1]))
    return l1_loss.item(), lipip.item(), ssim.item(), psnr.item()


def check_loss(loss_tensor):
    has_nan = torch.isnan(loss_tensor).any()
    has_inf = torch.isinf(loss_tensor).any()
    if has_nan or has_inf:
        return torch.tensor(0.0)
    else:
        return loss_tensor


def validation(
        sp_vae,
        val_data,
        sp_loss,
        erode_layer,
        tb_writer,
        weight_dtype,
        global_step,
        accelerator,
        feat_type,
        device,
):
    torch.cuda.empty_cache()
    val_image_num = 9
    with torch.no_grad():
        val_images = []
        total_l1_loss = 0.0
        total_psnr = 0.0
        total_lipip = 0.0
        total_ssim = 0.0
        total_samples = 0
        for batch in val_data:
            with accelerator.accumulate(sp_vae):
                # Convert images to latent space
                sp_tensor = batch["sp_tensor"][0].to(device, weight_dtype)
                sp_gt_image = batch["ref_images"][0].to(device)
                sp_extrinsics = batch["ref_w2cs"][0].to(device, torch.float32)
                sp_intrinsics = batch["intrinsic"][0].to(device, torch.float32)

                voxel_normal = sp_tensor.feats[:, :3]

                if feat_type in ['flux16', 'hierflux']:
                    sp_tensor = sp_tensor.replace(feats=sp_tensor.feats[:, 3:])

                encoder_results = sp_vae.module.encoder_forward(sp_tensor, sample_posterior=False, return_raw=True)
                sp_z, mean, logvar = encoder_results

                sp_dec_result = sp_vae.module.decoder_forward(sp_z)[0]

            sp_dec_result.convert_to_f32()
            render_result = sp_vae.module.render_forward(sp_dec_result, sp_extrinsics, sp_intrinsics)
            render_image = render_result['render'][..., :3]

            render_mask_result = sp_vae.module.render_mask(sp_dec_result, sp_extrinsics, sp_intrinsics, down_scale=8)
            render_valid_mask = render_mask_result['render'][..., :1]
            render_valid_erode_mask = erode_layer(render_valid_mask, iters=3, down_scale=8).permute(0, 2, 3, 1)
            render_invalid_mask = ~render_valid_erode_mask[..., 0]

            render_valid_erode_mask = render_valid_erode_mask.repeat(1, 1, 1, 3)
            cur_image = torch.cat([render_image[0], sp_gt_image[0], render_valid_erode_mask[0]],
                                  dim=1).detach().cpu().numpy()
            cur_image = np.clip(cur_image, 0, 1.0)
            if len(val_images) < val_image_num and accelerator.is_main_process:
                val_images.append(cur_image)
            # print(render_image.shape, render_invalid_mask.shape, sp_gt_image.shape)

            image_loss = sp_loss.l1_loss(render_image, sp_gt_image, input_invalid_mask=render_invalid_mask)
            ssim_loss = sp_loss.ssim_loss(render_image, sp_gt_image, input_invalid_mask=render_invalid_mask)
            lpips_loss = sp_loss.lpips_loss(render_image, sp_gt_image, input_invalid_mask=render_invalid_mask)
            psnr_loss = sp_loss.psnr_loss(render_image, sp_gt_image, input_invalid_mask=render_invalid_mask)

            total_l1_loss += image_loss
            total_lipip += lpips_loss
            total_ssim += ssim_loss
            total_psnr += psnr_loss
            total_samples += 1
            # if global_step <= 2 and total_samples > 20:
            #     break

            # print(tensor_img.size())
        if accelerator.is_main_process:
            for i in range(3):
                cur_val_images = val_images[i * 3:(i + 1) * 3]
                cur_val_images = np.stack(cur_val_images, axis=0)
                tb_writer.add_images("val_image{}".format(i), np.transpose(cur_val_images, (0, 3, 1, 2)), global_step)

        # print(total_l1_loss, total_lipip, total_ssim, total_psnr, total_samples)
        l1_loss, lipip, ssim, psnr = gather_results(total_l1_loss, total_lipip, total_ssim, total_psnr, total_samples)
        if accelerator.is_main_process:
            print('Validation Metics:l1_loss:{} lipip:{} ssim:{}   psnr:{}'.format(l1_loss, lipip, ssim, psnr))
            tb_writer.add_scalar('val/l1_loss', l1_loss, global_step)
            tb_writer.add_scalar('val/lipip', lipip, global_step)
            tb_writer.add_scalar('val/ssim', ssim, global_step)
            tb_writer.add_scalar('val/psnr', psnr, global_step)


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="VAE training script.")
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help=(
            "Revision of pretrained model identifier from huggingface.co/models. Trainable model components should be"
            " float32 precision."
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="A seed for reproducible training."
    )
    parser.add_argument(
        "--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use."
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["fp32", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU. "
        ),
    )
    parser.add_argument(
        "--set_grads_to_none",
        action="store_true",
        help=(
            "Save more memory by using setting grads to None instead of zero. Be aware, that this changes certain"
            " behaviors, so disable this argument if it causes any problems. More info:"
            " https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html"
        ),
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--dlc_flag",
        action="store_true",
    )
    parser.add_argument(
        "--data_type",
        type=str,
        default="imagenet",
    )
    parser.add_argument(
        "--res_warm_up_steps",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--use_ema",
        type=bool,
        default=True,
    )
    program_args, other_args = parser.parse_known_args()
    return program_args, other_args


def collate_fn(examples):
    ref_images = torch.stack([example["ref_images"] for example in examples])
    ref_images = ref_images.to(memory_format=torch.contiguous_format).float()

    ref_w2cs = torch.stack([example["ref_w2cs"] for example in examples])
    ref_w2cs = ref_w2cs.to(memory_format=torch.contiguous_format).float()

    intrinsic = torch.stack([example["intrinsic"] for example in examples])
    intrinsic = intrinsic.to(memory_format=torch.contiguous_format).float()

    # grid_idxs = torch.stack([example["grid_idxs"] for example in examples])
    # grid_idxs = grid_idxs.to(memory_format=torch.contiguous_format).long()
    sp_tensor = [example["sp_tensor"] for example in examples]
    # sp_tensor = sp_tensor.to(memory_format=torch.contiguous_format)
    return {
        "ref_images": ref_images,
        "ref_w2cs": ref_w2cs,
        "intrinsic": intrinsic,
        "sp_tensor": sp_tensor,
    }


def main(args):
    # logging_dir = Path(args.output_dir, args.logging_dir)
    # ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    # accelerator = Accelerator(
    #     gradient_accumulation_steps=args.gradient_accumulation_steps,
    #     mixed_precision=args.mixed_precision,
    #     log_with=args.report_to,
    #     project_config=accelerator_project_config,
    #     kwargs_handlers=[ddp_kwargs],
    # )

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=os.path.join(args.output_dir, "logs"))
    deepspeed_plugin = DeepSpeedPlugin(hf_ds_config='deepspeedconfig_fp16.json', zero3_init_flag=False)
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.train_params.gradient_accumulation_steps,
        mixed_precision="fp16",
        deepspeed_plugin=deepspeed_plugin,
        # log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs],
    )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        tmp_log_dir = os.path.join(args.output_dir, "logs")
        os.makedirs(tmp_log_dir, exist_ok=True)

        writer = SummaryWriter(tmp_log_dir)
        yaml_save_path = os.path.join(args.output_dir, 'config.yaml')
        save_yaml(args, yaml_save_path)
    else:
        writer = None

    if hasattr(args, 'seed'):
        set_seed(args.seed)
        print('RanK:{} Seed:{}'.format(accelerator.process_index, args.seed))
        
    # slat_enc_swin8_B_64l8_fp16.json
    sp_vae = SparseFluxVAE(args)
    sp_loss = SpVaeLoss(args.loss)

    trainable_params = compute_params(sp_vae)
    print('[TexVAE]Params:{}M'.format(trainable_params))

    if args.use_ema:
        ema_model = copy.deepcopy(sp_vae)
        ema_model = EMAModel(
            ema_model.parameters(),
            foreach=True,
            decay=args.ema_decay,
            ema_decay_step=args.ema_decay_step,
        )
    else:
        ema_model = None

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        return model

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    scaler = None
    if args.train_params.mixed_precision == "fp16":
        weight_dtype = torch.float16
        scaler = torch.cuda.amp.GradScaler()
        # scaler = None
    elif args.train_params.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        scaler = None

    params_to_optimize = list(sp_vae.parameters())
    optimizer_class = torch.optim.AdamW
    optimizer = optimizer_class(
        params_to_optimize,
        lr=args.learning_rate.init,
        betas=(args.learning_rate.adam_beta1, args.learning_rate.adam_beta2),
        weight_decay=args.learning_rate.adam_weight_decay,
        eps=args.learning_rate.adam_epsilon,
    )

    if os.path.isfile(args.pretrained_path):
        if args.use_ema:
            print("[Load Pretrained] Model:to model and ema_model, path:{}".format(args.pretrained_path))
            weights = torch.load(args.pretrained_path, map_location="cpu")
            # here the weights are different from ema_model (maybe some new weights are in ema_model/unet)
            sp_vae.load_state_dict(weights['module'], strict=True)  # unet load first
            ema_model.load_state_dict({"shadow_params": [p.clone().detach() for p in list(sp_vae.parameters())]})
        else:
            print("[Load Pretrained] Model to model, path:{}".format(args.pretrained_path))
            weights = torch.load(args.pretrained_path, map_location="cpu")
            sp_vae.load_state_dict(weights['module'], strict=True)

    train_dataset = GSVAEDataset(**args.train_data_params)
    if args.train_data_params.use_height_sampling:
        sample_weights = torch.from_numpy(train_dataset.heights)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=sample_weights.shape[0],
            replacement=True
        )
        print('[train_dataloader]using height sampling')
        # Create DataLoader with sampler
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            sampler=sampler,  # Add the sampler here
            shuffle=False,  # Must be False when using a sampler
            collate_fn=collate_fn,
            batch_size=args.train_params.train_batch_size,
            num_workers=args.train_val_num_workers,
        )

    else:
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            shuffle=True,
            collate_fn=collate_fn,
            batch_size=args.train_params.train_batch_size,
            num_workers=args.train_val_num_workers,
        )

    val_dataset = GSVAEDataset(**args.val_data_params)
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        shuffle=False,
        collate_fn=collate_fn,
        batch_size=1,
        num_workers=args.train_val_num_workers,
    )

    # 定义 CosineAnnealingLR 调度器
    T_max = args.train_params.max_train_steps  # 总周期
    eta_min = 1e-7  # 最小学习率
    lr_scheduler = WarmupIterLRScheduler(optimizer, total_iters=args.train_params.max_train_steps, **args.learning_rate)

    sp_vae, optimizer, train_dataloader, val_dataloader = accelerator.prepare(sp_vae, optimizer, train_dataloader, val_dataloader)

    sp_loss.to(sp_vae.device)
    erode_layer = ErodeConvLayer().eval()
    erode_layer.to(sp_vae.device)

    if args.use_ema:
        ema_model.to(accelerator.device, dtype=weight_dtype)

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.train_params.gradient_accumulation_steps)
    if args.train_params.max_train_steps is None:
        args.train_params.max_train_steps = args.train_params.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.train_params.gradient_accumulation_steps)

    if overrode_max_train_steps:
        args.train_params.max_train_steps = args.train_params.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.train_params.num_train_epochs = math.ceil(args.train_params.max_train_steps / num_update_steps_per_epoch)

    # Train!
    total_batch_size = (
            args.train_params.train_batch_size * dist.get_world_size() * args.train_params.gradient_accumulation_steps)
    if accelerator.is_main_process:
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
        logger.info(f"  Num Epochs = {args.train_params.num_train_epochs}")
        logger.info(f"  Instantaneous batch size per device = {args.train_params.train_batch_size}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {args.train_params.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {args.train_params.max_train_steps}")

    initial_global_step = 0
    global_step = 0
    first_epoch = 0
    visual_num = 25
    visual_stride = len(train_dataloader) // visual_num
    visual_stride = max(visual_stride, 30)

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.train_params.visual_key, config=tracker_config)

    # Some configurations require autocast to be disabled.
    enable_autocast = True
    if torch.backends.mps.is_available() or (accelerator.mixed_precision == "fp16" or accelerator.mixed_precision == "bf16"):
        enable_autocast = False

    progress_bar = tqdm(range(0, args.train_params.max_train_steps), initial=initial_global_step, desc="Steps",
                        disable=not accelerator.is_main_process, )

    feat_type = args.feat_type
    device = sp_vae.device
    iter_count = 0
    watermask_rect = None
    for epoch in range(first_epoch, args.train_params.num_train_epochs):
        train_loss = 0.0

        last_loss_dict = {}
        sub_iter = 0
        for step, batch in enumerate(train_dataloader):

            # Run the forward pass with autocast
            with accelerator.accumulate(sp_vae):
                # Convert images to latent space
                # target = batch["pixel_values"].to(device, dtype=weight_dtype)
                sp_tensor = batch["sp_tensor"][0].to(device, weight_dtype)
                sp_gt_image = batch["ref_images"][0].to(device)
                sp_extrinsics = batch["ref_w2cs"][0].to(device, torch.float32)
                sp_intrinsics = batch["intrinsic"][0].to(device, torch.float32)
                # print(sp_extrinsics.shape, sp_intrinsics.shape)

                voxel_normal = sp_tensor.feats[:, :3]

                if feat_type in ['flux16', 'hierflux']:
                    sp_tensor = sp_tensor.replace(feats=sp_tensor.feats[:, 3:])

                encoder_results = sp_vae.module.encoder_forward(sp_tensor, sample_posterior=True, return_raw=True)
                sp_z, mean, logvar = encoder_results

                sp_dec_result = sp_vae.module.decoder_forward(sp_z)[0]

            kl_loss = sp_loss.kl_loss([mean.to(torch.float32)], [logvar.to(torch.float32)])
            kl_loss = check_loss(kl_loss) * sp_loss.kl_weight
            sp_dec_result.convert_to_f32()
            voxel_normal = voxel_normal.unsqueeze(1).to(torch.float32)

            render_result = sp_vae.module.render_forward(sp_dec_result, sp_extrinsics, sp_intrinsics)
            render_image = render_result['render'][..., :3]

            with torch.no_grad():
                render_mask_result = sp_vae.module.render_mask(sp_dec_result, sp_extrinsics, sp_intrinsics,
                                                               down_scale=8, voxel_normal=voxel_normal)
                render_valid_mask = render_mask_result['alphas'][..., :1]  # 0.7820
                view_mask = render_mask_result['view_mask'].unsqueeze(-1)

                view_mask = erode_layer(view_mask, iters=1, down_scale=8).permute(0, 2, 3, 1)
                render_valid_erode_mask = erode_layer(render_valid_mask, iters=4, down_scale=8).permute(0, 2, 3, 1)

                render_valid_erode_mask = torch.logical_and(view_mask, render_valid_erode_mask)

                if watermask_rect is None:
                    watermask_rect = watermark_mask(render_valid_erode_mask.shape[1:3])
                render_valid_erode_mask[:, watermask_rect[1]:watermask_rect[3], watermask_rect[0]:watermask_rect[2]] = False

                valid_mask = torch.sum(sp_gt_image, dim=-1, keepdim=True) > 0.0196 #5/255, filter empty image area
                render_valid_erode_mask = torch.logical_and(valid_mask, render_valid_erode_mask)
                render_invalid_mask = ~render_valid_erode_mask[..., 0]

            # print('ValidCount:{}   InvalidMask:{}'.format(torch.sum(render_result['alphas']), torch.sum(render_invalid_mask)))
            # print(render_valid_mask.shape, render_valid_erode_mask.shape)
            save_dir = './image_visual/'
            os.makedirs(save_dir, exist_ok=True)
            if step % visual_stride == 0 and accelerator.is_main_process:
                render_valid_mask = render_valid_mask.repeat(1, 1, 1, 3)
                render_valid_erode_mask = render_valid_erode_mask.repeat(1, 1, 1, 3)
                cur_sub_idx = 0
                cur_save_path = os.path.join(save_dir, '{}_render_{}.jpg'.format(args.train_params.visual_key, sub_iter))
                # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
                cur_image = torch.cat([sp_gt_image[cur_sub_idx],
                                       render_valid_erode_mask[cur_sub_idx], render_image[cur_sub_idx]],
                                      dim=1).detach().cpu().numpy()
                cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)[..., ::-1]
                cv2.imwrite(cur_save_path, cur_image)
                print('loss image: {}'.format(cur_save_path))

            sub_iter += 1

            if render_invalid_mask.sum() == render_invalid_mask.numel():
                mean_pred_value = render_image.mean()
                image_loss = (mean_pred_value.detach() + 1e-6 - mean_pred_value)
                ssim_loss = (mean_pred_value.detach() + 1e-6 - mean_pred_value)
                lpips_loss = (mean_pred_value.detach() + 1e-6 - mean_pred_value)
                print('Warning:invalid_mask is full, step:{}  fake loss:{}'.format(global_step, image_loss.item()))
            else:
                # print(render_image.shape, render_invalid_mask.shape, sp_gt_image.shape)
                sp_gt_image[render_invalid_mask] = render_image[render_invalid_mask].detach()
                image_loss = sp_loss.l1_loss(render_image, sp_gt_image)
                ssim_loss = sp_loss.ssim_loss(render_image, sp_gt_image)
                if sp_loss.lpips_weight > 0:
                    lpips_loss = sp_loss.lpips_loss(render_image, sp_gt_image)
                    lpips_loss = check_loss(lpips_loss) * sp_loss.lpips_weight

            image_loss = check_loss(image_loss) * sp_loss.pixel_weight
            ssim_loss = check_loss(ssim_loss) * sp_loss.ssim_weight

            loss = kl_loss + image_loss + ssim_loss
            if sp_loss.lpips_weight > 0:
                loss += lpips_loss
            loss = loss / args.train_params.gradient_accumulation_steps  # normalize loss to account for batch accumulation

            # do backward
            accelerator.backward(loss)

            # do update
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(params_to_optimize, args.learning_rate.max_grad_norm)
                if args.use_ema:
                    ema_model.step(sp_vae.parameters())

            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            progress_bar.update(1)

            if global_step % args.train_params.validation_steps == 0 or (global_step + 1) == args.train_params.max_train_steps:
                if args.use_ema:
                    # Store the UNet parameters temporarily and load the EMA parameters to perform inference.
                    ema_model.store(sp_vae.parameters())
                    ema_model.copy_to(sp_vae.parameters())
                validation(sp_vae, val_dataloader, sp_loss, erode_layer, writer, weight_dtype, global_step, accelerator, args.feat_type, device)
                if args.use_ema:
                    # Switch back to the original UNet parameters.
                    ema_model.restore(sp_vae.parameters())

            global_step += 1
            if accelerator.is_main_process and \
                    (global_step % args.train_params.checkpointing_steps == 0 or
                     (global_step + 1) == args.train_params.max_train_steps):
                if args.use_ema:
                    # Store the UNet parameters temporarily and load the EMA parameters to perform inference.
                    ema_model.store(sp_vae.parameters())
                    ema_model.copy_to(sp_vae.parameters())
                    save_path = f"sp_vae_ema_{global_step}.pt"
                else:
                    save_path = f"sp_vae_{global_step}.pt"
                torch.save(
                        {
                            "module": unwrap_model(sp_vae).state_dict(),
                            "optimizer_state_dict": unwrap_model(optimizer).state_dict(),
                            "scheduler_state_dict": unwrap_model(lr_scheduler).state_dict(),
                        },
                        os.path.join(args.output_dir, save_path),
                    )
                if args.use_ema:
                    # Switch back to the original UNet parameters.
                    ema_model.restore(sp_vae.parameters())

            logs = {
                "total_loss": loss.detach().item(),
                "kl_loss": kl_loss.detach().item(),
                "image_loss": image_loss.detach().item(),
                "ssim_loss": ssim_loss.detach().item(),
                "lr": lr_scheduler.get_last_lr()[0],
            }

            if args.use_ema:
                logs['ema_decay'] = ema_model.cur_decay_value

            if sp_loss.lpips_weight > 0:
                logs['lpips_loss'] = lpips_loss.detach().item()

            if global_step % 20 == 0 and accelerator.is_main_process:
                for cur_key in logs:
                    writer.add_scalar('train/{}'.format(cur_key), logs[cur_key], global_step)

            # logger.log(logs, step=global_step)
            progress_bar.set_postfix(**logs)

            if global_step % args.train_params.cuda_cache_stride == 0:
                torch.cuda.empty_cache()

            if global_step >= args.train_params.max_train_steps:
                break

    accelerator.end_training()


if __name__ == "__main__":
    program_args, other_args = parse_args()
    model_parser = exp.ArgumentParserX(base_config_path='configs/default.yaml')
    model_args = model_parser.parse_args(other_args)
    main(model_args)

