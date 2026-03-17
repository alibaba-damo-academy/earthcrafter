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


def gather_variable_length_tensors(data_a):
    world_size = dist.get_world_size()

    # First, gather the sizes from all processes
    local_size = torch.tensor([data_a.shape[0]], device=data_a.device)
    all_sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(all_sizes, local_size)
    all_sizes = [size.item() for size in all_sizes]

    # Find maximum size
    max_size = max(all_sizes)

    # Pad local tensor to max_size
    other_dims = list(data_a.shape[1:])
    padding_size = [max_size - data_a.shape[0]] + [0] * len(other_dims)
    padded_data = torch.nn.functional.pad(data_a, (0, 0) * len(other_dims) + (0, padding_size[0]))

    # Gather all tensors
    gathered_tensors = [torch.zeros((max_size, *other_dims),
                                    dtype=data_a.dtype,
                                    device=data_a.device) for _ in range(world_size)]
    dist.all_gather(gathered_tensors, padded_data)

    # Remove padding
    gathered_tensors = [tensor[:size] for tensor, size in zip(gathered_tensors, all_sizes)]

    gathered_tensors = torch.cat(gathered_tensors, dim=0)
    return gathered_tensors


class OnlineStats:
    def __init__(self, feature_dim, device='cuda'):
        """
        Initialize online statistics calculator with PyTorch tensors

        Args:
            feature_dim: dimension of features (8 in your case)
            device: computing device (cuda/cpu)
        """
        self.device = device
        self.n = torch.zeros(1, dtype=torch.float64, device=device)
        self.mean = torch.zeros(feature_dim, dtype=torch.float64, device=device)
        self.M2 = torch.zeros(feature_dim, dtype=torch.float64, device=device)

    def update(self, batch_features):
        """
        Update statistics with a batch of features
        batch_features: torch tensor of shape (batch_size, feature_dim)
        """
        batch_size = batch_features.size(0)
        self.n += batch_size

        batch_features = batch_features.type(self.mean.dtype)
        delta = batch_features - self.mean
        self.mean += torch.sum(delta, dim=0) / self.n
        delta2 = batch_features - self.mean
        self.M2 += torch.sum(delta * delta2, dim=0)

    def get_mean(self):
        return self.mean

    def get_variance(self):
        if self.n < 2:
            return torch.zeros_like(self.mean)
        return self.M2 / (self.n - 1)

    def get_std(self):
        return torch.sqrt(self.get_variance())


def main(args):
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir,
                                                      logging_dir=os.path.join(args.output_dir, "logs"))
    deepspeed_plugin = DeepSpeedPlugin(hf_ds_config='deepspeedconfig_bf16.json', zero3_init_flag=False)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.train_params.gradient_accumulation_steps,
        mixed_precision="bf16",
        # deepspeed_plugin=deepspeed_plugin,
        # log_with=args.report_to,
        project_config=accelerator_project_config,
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
    else:
        writer = None

    # slat_enc_swin8_B_64l8_fp16.json
    sp_vae = SparseFluxVAE(args)

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if args.train_params.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif args.train_params.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    print("[Load Pretrained] Model to model, path:{}".format(args.pretrained_path))
    assert os.path.isfile(args.pretrained_path)
    weights = torch.load(args.pretrained_path, map_location="cpu")
    sp_vae.load_state_dict(weights['module'], strict=True)

    train_dataset = GSVAEDataset(**args.train_data_params)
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

    sp_vae.to(weight_dtype)
    # 定义 CosineAnnealingLR 调度器
    sp_vae, train_dataloader, val_dataloader = accelerator.prepare(sp_vae, train_dataloader, val_dataloader)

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

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.train_params.visual_key, config=tracker_config)

    device = sp_vae.device
    stats = OnlineStats(feature_dim=args.latent_channels)  # for 8-dimensional features

    sample_posterior = False
    for step, batch in enumerate(val_dataloader):
        # Run the forward pass with autocast
        with torch.no_grad():
            # Convert images to latent space
            # target = batch["pixel_values"].to(device, dtype=weight_dtype)
            sp_tensor = batch["sp_tensor"][0].to(device, weight_dtype)
            encoder_results = sp_vae.module.encoder_forward(sp_tensor, sample_posterior=sample_posterior, return_raw=True)
            sp_z, mean, logvar = encoder_results
            latent_feats = sp_z.feats
            stats.update(latent_feats)

        if accelerator.is_main_process and step % 500 == 0:
            torch.cuda.empty_cache()
            print(f"Processed {step} samples")
            print(f"Current mean: {stats.get_mean().cpu().numpy()}")
            print(f"Current std: {stats.get_std().cpu().numpy()}")

        if step > 10000:
            break
    mean = stats.mean.reshape(1, -1)
    n = stats.n.reshape(1, -1)
    m2 = stats.M2.reshape(1, -1)

    gathered_mean = gather_variable_length_tensors(mean)
    gathered_n = gather_variable_length_tensors(n)
    gathered_m2 = gather_variable_length_tensors(m2)

    std = torch.sqrt(gathered_m2.sum(dim=0) / (gathered_n.sum() - 1))
    mean = torch.mean(gathered_mean, dim=0)
    if accelerator.is_main_process:
        print('gathered_m2', gathered_m2.shape)
        print('n:', gathered_n.sum(), len(train_dataloader) * accelerator.num_processes, gathered_n.shape)
        print('gathered_mean', gathered_mean.shape)

        print(mean.cpu().numpy())
        print(std.cpu().numpy())

    save_path = 'latent_stastics_online_temp_{}.pkl'.format(sample_posterior)
    if accelerator.is_main_process:
        torch.save(
            {
                "mean": mean.cpu().detach(),
                "std": std.cpu().detach(),
            },
            os.path.join(args.output_dir, save_path),
        )
        print('save to: {}'.format(os.path.join(args.output_dir, save_path)))


if __name__ == "__main__":
    program_args, other_args = parse_args()
    model_parser = exp.ArgumentParserX(base_config_path='configs/default.yaml')
    model_args = model_parser.parse_args(other_args)
    main(model_args)


