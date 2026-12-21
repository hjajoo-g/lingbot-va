# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import argparse
import math
import os
import statistics
import sys
import time
from pathlib import Path
try:
    import wandb
except ImportError:
    wandb = None

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)
from safetensors.torch import save_file, load_file
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs import VA_CONFIGS
from distributed.fsdp import shard_model, apply_ac
from distributed.util import (
    _configure_model, 
    init_distributed, 
    dist_mean, 
    dist_max
)
from einops import rearrange
from modules.model import FlexAttnFunc
from modules.utils import (
    load_transformer,
)
from utils import (
    init_logger, 
    logger, 
    get_mesh_id, 
    sample_timestep_id,
    data_seq_to_patch,
    warmup_constant_lambda,
    FlowMatchScheduler
)

from dataset import MultiLatentLeRobotDataset
import gc


class Trainer:
    def __init__(self, config):
        if config.enable_wandb and config.rank == 0:
            if wandb is None:
                raise ImportError("wandb is required when enable_wandb=True")
            wandb.login(host=os.environ['WANDB_BASE_URL'], key=os.environ['WANDB_API_KEY'])
            self.wandb = wandb
            self.wandb.init(
                entity=os.environ["WANDB_TEAM_NAME"],
                project=os.getenv("WANDB_PROJECT", "va_robotwin"),
                # dir=log_dir,
                config=config,
                mode="online",
                name='test_lln'
                # name=os.path.basename(os.path.normpath(job_config.job.dump_folder))
            )
            logger.info("WandB logging enabled")
        self.step = 0
        self.config = config
        self.device = torch.device(f"cuda:{config.local_rank}")
        self.dtype = config.param_dtype
        self.patch_size = config.patch_size

        # Load models
        logger.info("Loading models...")

        # Load and shard transformer with FSDP
        logger.info("Loading transformer...")

        if hasattr(config, 'resume_from') and config.resume_from:
            transformer_path = os.path.join(config.resume_from, 'transformer')
            if config.rank == 0:
                logger.info(f"Resuming from checkpoint: {transformer_path}")
        else:
            transformer_path = os.path.join(config.wan22_pretrained_model_name_or_path, 'transformer')

        self.transformer = load_transformer(
            transformer_path,
            torch_dtype=torch.float32,
            torch_device='cpu',
            attn_mode="flex"
        )

        logger.info("Setting up activation checkpointing ...")
        apply_ac(self.transformer)

        logger.info("Setting up FSDP...")
        shard_fn = shard_model
        self.transformer = _configure_model(
            model=self.transformer,
            shard_fn=shard_fn,
            param_dtype=self.dtype,
            device=self.device,
            eval_mode=False,
        )
        self.transformer.train()
        self.transformer.requires_grad_(True)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            [p for p in self.transformer.parameters() if p.requires_grad],
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=1e-8,
            weight_decay=config.weight_decay,
            fused=True,
            foreach=False,
        )

        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, 
            lr_lambda=lambda step: warmup_constant_lambda(step, warmup_steps=config.warmup_steps))

        # Setup dataloaders
        logger.info("Setting up datasets...")
        pack_mode = getattr(config, 'pack_mode', 'native')
        pack_seq_len = getattr(config, 'pack_seq_len', None)
        if pack_mode == 'pack':
            if pack_seq_len is None or pack_seq_len < 1:
                raise ValueError(f"pack_mode='pack' requires pack_seq_len > 0, got {pack_seq_len!r}")
            if config.batch_size != 1:
                raise ValueError(f"pack_mode='pack' requires batch_size == 1, got {config.batch_size}")

        dataset_kwargs = {}
        init_worker = getattr(config, 'init_worker', None)
        if init_worker is not None:
            dataset_kwargs['num_init_worker'] = init_worker
        if getattr(config, 'parquet_only', False):
            dataset_kwargs['parquet_only'] = True
        train_dataset = MultiLatentLeRobotDataset(config=config, **dataset_kwargs)
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=config.world_size,
            rank=config.rank,
            shuffle=True,
            seed=42
        ) if config.world_size > 1 else None
        loader_kwargs = {}
        if config.load_worker > 0:
            loader_kwargs['persistent_workers'] = True
            if pack_mode == 'pack':
                loader_kwargs['prefetch_factor'] = 8
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=(train_sampler is None), 
            num_workers=config.load_worker,
            sampler=train_sampler,
            **loader_kwargs,
        )

        self.train_scheduler_latent = FlowMatchScheduler(shift=self.config.snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_latent.set_timesteps(1000, training=True)
        self.train_scheduler_action = FlowMatchScheduler(shift=self.config.action_snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_action.set_timesteps(1000, training=True)

        self.save_dir = Path(config.save_root) / "checkpoints"
        if config.save_interval > 0:
            self.save_dir.mkdir(parents=True, exist_ok=True)

        self.gradient_accumulation_steps = getattr(config, 'gradient_accumulation_steps', 1)
        self.train_loader_iter = None
        self._pending_episode = None
        # if hasattr(config, 'resume_from') and config.resume_from:
        #     self._load_training_state(config.resume_from)
    
    def _get_next_episode(self):
        """Get next single batch from iterator, resetting if epoch finishes."""
        if self.train_loader_iter is None:
            self.train_loader_iter = iter(self.train_loader)
        
        try:
            batch = next(self.train_loader_iter)
        except StopIteration:
            # Reset sampler and iterator when epoch finishes
            if hasattr(self.train_loader.sampler, 'set_epoch'):
                self.train_loader.sampler.set_epoch(self.train_loader.sampler.epoch + 1)
            self.train_loader_iter = iter(self.train_loader)
            batch = next(self.train_loader_iter)
        
        return batch

    def _pack_episodes(self, pack_seq_len):
        """Pack distinct real episodes greedily up to pack_seq_len without repeating."""
        patch_f, patch_h, patch_w = self.patch_size
        if patch_f != 1:
            raise ValueError(f"Expected patch_f == 1 for temporal packing, got {patch_f}")

        clips = []
        acc_toks = 0
        max_scans = max(len(self.train_loader) + 1, 64)
        scanned = 0
        while scanned < max_scans:
            if self._pending_episode is not None:
                ep = self._pending_episode
                self._pending_episode = None
            else:
                ep = self._get_next_episode()
            scanned += 1

            ep_lat = ep['latents']
            ep_act = ep['actions']
            _, _, ep_L_F, ep_L_H, ep_L_W = ep_lat.shape
            _, _, ep_A_F, ep_A_H, ep_A_W = ep_act.shape
            if ep_L_F != ep_A_F:
                raise ValueError(f"Latent frames ({ep_L_F}) != action frames ({ep_A_F})")
            toks_per_frame = 2 * ((ep_L_H // patch_h) * (ep_L_W // patch_w) + ep_A_H * ep_A_W)
            ep_toks = ep_L_F * toks_per_frame

            if ep_toks > pack_seq_len:
                continue
            if clips and acc_toks + ep_toks > pack_seq_len:
                self._pending_episode = ep
                break
            clips.append(ep)
            acc_toks += ep_toks

        if not clips:
            raise ValueError(f"No episodes fit within pack_seq_len={pack_seq_len}")

        text_embs = []
        for ep in clips:
            te = ep['text_emb']
            while te.ndim > 2 and te.shape[0] == 1:
                te = te.squeeze(0)
            if te.ndim != 2:
                raise ValueError(f"Expected 2D text_emb per episode, got {te.shape}")
            text_embs.append(te)

        return {
            'latents': torch.cat([c['latents'] for c in clips], dim=2),
            'actions': torch.cat([c['actions'] for c in clips], dim=2),
            'actions_mask': torch.cat([c['actions_mask'] for c in clips], dim=2),
            'text_emb': torch.stack(text_embs, dim=0),
            'clip_frame_counts': [int(c['latents'].shape[2]) for c in clips],
        }

    def _get_next_batch(self):
        """Get next batch, packing multiple episodes when pack_mode == 'pack'."""
        if getattr(self.config, 'pack_mode', 'native') == 'pack':
            return self._pack_episodes(self.config.pack_seq_len)
        return self._get_next_episode()

    @torch.no_grad()
    def _add_noise(self, latent, train_scheduler, action_mask=False, action_mode=False, noisy_cond_prob=0., clip_frame_counts=None):
        if clip_frame_counts is not None and len(clip_frame_counts) > 1:
            # Reset RoPE grid_id and noise timesteps independently for each packed episode.
            lat_splits = torch.split(latent, clip_frame_counts, dim=2)
            has_mask = torch.is_tensor(action_mask)
            msk_splits = (
                torch.split(action_mask, clip_frame_counts, dim=2)
                if has_mask
                else [action_mask] * len(clip_frame_counts)
            )
            parts = [
                self._add_noise(
                    ls,
                    train_scheduler,
                    action_mask=ms,
                    action_mode=action_mode,
                    noisy_cond_prob=noisy_cond_prob,
                )
                for ls, ms in zip(lat_splits, msk_splits)
            ]
            return {
                k: torch.cat([p[k] for p in parts], dim=1 if k.endswith('timesteps') else 2)
                for k in parts[0]
            }

        B, C, F, H, W = latent.shape

        timestep_ids = sample_timestep_id(batch_size=F, num_train_timesteps=train_scheduler.num_train_timesteps)
        noise = torch.zeros_like(latent).normal_()
        timesteps = train_scheduler.timesteps[timestep_ids].to(device=self.device)
        noisy_latents =train_scheduler.add_noise(latent, noise, timesteps, t_dim=2)
        targets =train_scheduler.training_target(latent, noise, timesteps)

        patch_f, patch_h, patch_w = self.patch_size
        if action_mode:
            patch_f = patch_h = patch_w = 1
        
        latent_grid_id = get_mesh_id(
            latent.shape[-3] // patch_f,  # F
            latent.shape[-2] // patch_h,  # H
            latent.shape[-1] // patch_w,  # W
            t=1 if action_mode else 0,  # 1 for action mode (0 for latent), not used
            f_w=1,
            f_shift=0,
            action=action_mode
        ).to(self.device)  # shape: [4, seq_len]
        latent_grid_id = latent_grid_id[None].repeat(B, 1, 1)

        if torch.rand(1).item() < noisy_cond_prob:
            cond_timestep_ids = sample_timestep_id(
                    batch_size=F,
                    min_timestep_bd=0.5, 
                    max_timestep_bd=1.0, 
                    num_train_timesteps=train_scheduler.num_train_timesteps,
                )
            noise = torch.zeros_like(latent).normal_()
            cond_timesteps = train_scheduler.timesteps[cond_timestep_ids].to(device=self.device)
            latent = train_scheduler.add_noise(latent, noise, cond_timesteps, t_dim=2)
        else:
            cond_timesteps = torch.zeros_like(timesteps)

        if action_mask is not None:
            noisy_latents *= action_mask.float()
            targets *= action_mask.float()
            latent *= action_mask.float()

        return dict(
            timesteps=timesteps[None].repeat(B, 1),
            noisy_latents=noisy_latents,
            targets=targets,
            latent=latent,
            cond_timesteps=cond_timesteps[None].repeat(B, 1),
            grid_id=latent_grid_id,
        )

    @torch.no_grad()
    def _apply_pack_seq_len(self, batch_dict):
        """Compute active/aligned token counts and validate PACK_SEQ_LEN bounds."""
        pack_seq_len = getattr(self.config, 'pack_seq_len', None)
        pack_mode = getattr(self.config, 'pack_mode', 'native')
        latents = batch_dict['latents']
        actions = batch_dict['actions']
        actions_mask = batch_dict['actions_mask']

        B, _, L_F, L_H, L_W = latents.shape
        _, _, A_F, A_H, A_W = actions.shape
        patch_f, patch_h, patch_w = self.patch_size
        if patch_f != 1:
            raise ValueError(f"Expected patch_f == 1 for temporal packing, got {patch_f}")
        if L_F != A_F:
            raise ValueError(f"Latent frames ({L_F}) != action frames ({A_F})")

        toks_per_frame = 2 * B * ((L_H // patch_h) * (L_W // patch_w) + A_H * A_W)
        if pack_seq_len is not None and pack_mode == 'pad':
            max_frames = pack_seq_len // toks_per_frame
            if max_frames < 1:
                raise ValueError(
                    f"pack_seq_len={pack_seq_len} is smaller than 1 frame ({toks_per_frame} tokens)"
                )
            if L_F > max_frames:
                latents = latents[:, :, :max_frames]
                actions = actions[:, :, :max_frames]
                actions_mask = actions_mask[:, :, :max_frames]
                L_F = max_frames
                batch_dict['latents'] = latents
                batch_dict['actions'] = actions
                batch_dict['actions_mask'] = actions_mask
        elif pack_mode == 'pack' and pack_seq_len is not None:
            if L_F * toks_per_frame > pack_seq_len:
                raise ValueError(
                    f"Packed tokens ({L_F * toks_per_frame}) exceed pack_seq_len={pack_seq_len}"
                )

        active_tokens = L_F * toks_per_frame
        use_pack = pack_seq_len is not None and pack_mode in ('pack', 'pad')
        target_tokens = pack_seq_len if use_pack else active_tokens
        aligned_tokens = ((target_tokens + 127) // 128) * 128
        return active_tokens, aligned_tokens, (pack_seq_len if use_pack else None)

    @torch.no_grad()
    def _prepare_input_dict(self, batch_dict):
        """Prepare input dict following infer code pattern from wan_va_server.py."""
        # Generate grid_id following infer code (no batch dimension yet)
        # For action mode: get_mesh_id(shape[-3], shape[-2], shape[-1], t=1, f_w=1, f_shift, action=True)
        clip_frame_counts = batch_dict.get('clip_frame_counts', None)
        latent_dict = self._add_noise(
            latent=batch_dict['latents'], 
            train_scheduler=self.train_scheduler_latent, 
            action_mask=None, 
            action_mode=False,
            noisy_cond_prob=0.5,
            clip_frame_counts=clip_frame_counts)
        
        action_dict = self._add_noise(
            latent=batch_dict['actions'], 
            train_scheduler=self.train_scheduler_action, 
            action_mask=batch_dict['actions_mask'], 
            action_mode=True,
            noisy_cond_prob=0.0,
            clip_frame_counts=clip_frame_counts)

        latent_dict['text_emb'] = batch_dict['text_emb']
        action_dict['text_emb'] = batch_dict['text_emb']
        action_dict['actions_mask'] = batch_dict['actions_mask']

        input_dict = {
            'latent_dict': latent_dict,
            'action_dict': action_dict,
            'chunk_size': torch.randint(1, 5, (1,)).item(),
            'window_size': torch.randint(4, 65, (1,)).item(),
            'clip_frame_counts': clip_frame_counts,
        }
        return input_dict

    def convert_input_format(self, input_dict):
        """Convert tensor entries in input dict to the target device."""
        for key, value in input_dict.items():
            if torch.is_tensor(value):
                input_dict[key] = value.to(self.device)
        return input_dict

    def compute_loss(self,
        input_dict,
        pred
    ):
        latent_pred, action_pred = pred
        action_pred = rearrange(action_pred, 'b (f n) c -> b c f n 1', f=input_dict['action_dict']['targets'].shape[-3])
        latent_pred = data_seq_to_patch(
                        self.patch_size, latent_pred,
                        input_dict['latent_dict']['targets'].shape[-3], input_dict['latent_dict']['targets'].shape[-2],
                        input_dict['latent_dict']['targets'].shape[-1], batch_size=latent_pred.shape[0])
        Bn, Fn = input_dict['latent_dict']['timesteps'].shape
        latent_loss_weight = self.train_scheduler_latent.training_weight(input_dict['latent_dict']['timesteps'].flatten()).reshape(Bn, Fn)
        action_loss_weight = self.train_scheduler_action.training_weight(input_dict['action_dict']['timesteps'].flatten()).reshape(Bn, Fn)

        # Frame-wise video loss calculation
        latent_loss = F.mse_loss(latent_pred.float(), input_dict['latent_dict']['targets'].float().detach(), reduction='none')
        latent_loss = latent_loss * latent_loss_weight[:, None, :, None, None]
        # Permute to (B, F, H, W, C) and flatten to (B*F, H*W*C)
        latent_loss = latent_loss.permute(0, 2, 3, 4, 1)  # (B, C, F, H, W) -> (B, F, H, W, C)
        latent_loss = latent_loss.flatten(0, 1).flatten(1)  # (B, F, H, W, C) -> (B*F, H*W*C)
        # Sum per frame and compute mask per frame
        latent_loss_per_frame = latent_loss.sum(dim=1)  # (B*F,)
        latent_mask_per_frame = torch.ones_like(latent_loss).sum(dim=1)  # (B*F,)
        latent_loss = (latent_loss_per_frame / (latent_mask_per_frame + 1e-6)).mean()

        # Frame-wise action loss calculation
        action_loss = F.mse_loss(action_pred.float(), input_dict['action_dict']['targets'].float().detach(), reduction='none')
        action_loss = action_loss * action_loss_weight[:, None, :, None, None]
        action_loss = action_loss * input_dict['action_dict']['actions_mask'].float()
        # Permute to (B, F, H, W, C) and flatten to (B*F, H*W*C)
        action_loss = action_loss.permute(0, 2, 3, 4, 1)  # (B, C, F, H, W) -> (B, F, H, W, C)
        action_mask = input_dict['action_dict']['actions_mask'].float().permute(0, 2, 3, 4, 1)  # (B, C, F, H, W) -> (B, F, H, W, C)
        action_loss = action_loss.flatten(0, 1).flatten(1)  # (B, F, H, W, C) -> (B*F, H*W*C)
        action_mask = action_mask.flatten(0, 1).flatten(1)  # (B, F, H, W, C) -> (B*F, H*W*C)
        # Sum per frame and normalize by mask per frame
        action_loss_per_frame = action_loss.sum(dim=1)  # (B*F,)
        action_mask_per_frame = action_mask.sum(dim=1)  # (B*F,)
        action_loss = (action_loss_per_frame / (action_mask_per_frame + 1e-6)).mean()

        return latent_loss / self.gradient_accumulation_steps, action_loss / self.gradient_accumulation_steps

    def _collect_benchmark_metrics(self, active_tokens, aligned_tokens, input_dict):
        """Collect per-microbatch sequence and FlexAttention sparsity telemetry."""
        attn_density = 1.0
        if FlexAttnFunc.attention_mask is not None:
            try:
                attn_density = max(
                    0.0, 1.0 - float(FlexAttnFunc.attention_mask.sparsity()) / 100.0
                )
            except Exception:
                attn_density = -1.0
        clip_frame_counts = input_dict.get('clip_frame_counts')
        return {
            'active_tokens': active_tokens,
            'aligned_tokens': aligned_tokens,
            'chunk_size': input_dict['chunk_size'],
            'window_size': input_dict['window_size'],
            'attn_density': attn_density,
            'num_clips': len(clip_frame_counts) if clip_frame_counts else 1,
        }

    def _train_step(self, batch, batch_idx):
        """Train a single batch, returns losses for logging."""
        batch = self.convert_input_format(batch)
        benchmark = getattr(self.config, 'benchmark', False)
        pack_seq_len = getattr(self.config, 'pack_seq_len', None)
        pack_mode = getattr(self.config, 'pack_mode', 'native')
        if benchmark or (pack_seq_len is not None and pack_mode != 'native'):
            active_tokens, aligned_tokens, effective_pack_seq_len = self._apply_pack_seq_len(batch)
        else:
            active_tokens = aligned_tokens = 0
            effective_pack_seq_len = None
        input_dict = self._prepare_input_dict(batch)
        
        should_sync = (batch_idx + 1) % self.gradient_accumulation_steps == 0
        
        if not should_sync:
            self.transformer.set_requires_gradient_sync(False)
        else:
            self.transformer.set_requires_gradient_sync(True)

        output = (
            self.transformer(input_dict, train_mode=True, pack_seq_len=effective_pack_seq_len)
            if effective_pack_seq_len is not None
            else self.transformer(input_dict, train_mode=True)
        )
        latent_loss, action_loss = self.compute_loss(input_dict, output)
        loss = latent_loss + action_loss

        loss.backward()

        losses = {'latent_loss': latent_loss.detach(), 'action_loss': action_loss.detach()}
        if benchmark:
            losses['bench_metrics'] = self._collect_benchmark_metrics(
                active_tokens, aligned_tokens, input_dict
            )
        
        # Only update weights after accumulating gradients
        if should_sync:
            total_norm = torch.nn.utils.clip_grad_norm_(self.transformer.parameters(), 2.0)
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()
            
            losses['total_norm'] = total_norm
            losses['should_log'] = True
        else:
            losses['should_log'] = False

        return losses

    def save_checkpoint(self,):
        """Save model checkpoint in the same format as pretrained model."""
        try:
            state_dict = get_model_state_dict(
                self.transformer,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            )
            state_dict_bf16 = {k: v.to(torch.bfloat16) for k, v in state_dict.items()}
            # optim_state = get_optimizer_state_dict(
            #         self.transformer, self.optimizer,
            #         options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            #     )

            # Only rank 0 saves the checkpoint
            if self.config.rank == 0:
                checkpoint_dir = self.save_dir / f"checkpoint_step_{self.step}"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                # Save transformer in the same format as pretrained model
                transformer_dir = checkpoint_dir / "transformer"
                transformer_dir.mkdir(parents=True, exist_ok=True)

                logger.info(f"Saving transformer to {transformer_dir}")

                # Manually save in diffusers format (outside FSDP context to avoid deadlock)
                # Save model weights
                model_file = transformer_dir / "diffusion_pytorch_model.safetensors"
                save_file(state_dict_bf16, model_file)

                # Save config (copy from original transformer config and update _name_or_path)
                config_file = transformer_dir / "config.json"
                config_dict = dict(self.transformer.config)
                config_dict.pop('_name_or_path', None)
                with open(config_file, 'w') as f:
                    json.dump(config_dict, f, indent=2)

                # # Save optimizer state and training metadata in PyTorch format
                # training_state_path = checkpoint_dir / "training_state.pt"
                # logger.info(f"Saving training state to {training_state_path}")
                # torch.save({
                #     'step': self.step,
                #     'optimizer_state_dict': optim_state,
                #     'config': vars(self.config),
                # }, training_state_path)

                logger.info(f"Checkpoint saved successfully at step {self.step}")

            # Synchronize all processes after saving
            if dist.is_initialized():
                dist.barrier()

        except Exception as e:
            if self.config.rank == 0:
                logger.error(f"Failed to save checkpoint: {e}")
                import traceback
                logger.error(traceback.format_exc())
            # Ensure all processes stay synchronized even on error
            if dist.is_initialized():
                dist.barrier()

    def _load_training_state(self, checkpoint_path):
        """Load training state (optimizer + step) after FSDP and optimizer creation."""
        checkpoint_dir = Path(checkpoint_path)
        training_state_path = checkpoint_dir / "training_state.pt"

        if not training_state_path.exists():
            if self.config.rank == 0:
                logger.warning(f"Training state not found: {training_state_path}, starting from step 0")
            return

        if self.config.rank == 0:
            logger.info(f"Loading training state from {training_state_path}")

        # All ranks load the training state directly
        training_state = torch.load(training_state_path, map_location='cpu', weights_only=False)

        # All ranks load optimizer state (required for FSDP)
        set_optimizer_state_dict(
            self.transformer, self.optimizer,
            optim_state_dict=training_state['optimizer_state_dict'],
            options=StateDictOptions(full_state_dict=True, strict=False)
        )
        self.step = training_state.get('step', 0)

        if self.config.rank == 0:
            logger.info(f"Training state loaded, resuming from step {self.step}")

        # Synchronize all ranks
        if dist.is_initialized():
            dist.barrier()

    def _estimate_step_flops(self, aligned_tokens, active_tokens, attn_density):
        """Estimate per-GPU forward+backward model FLOPs (excluding AC recompute)."""
        cfg = self.transformer.config
        num_layers = cfg.num_layers
        hidden_dim = cfg.num_attention_heads * cfg.attention_head_dim
        ffn_dim = cfg.ffn_dim
        # Per block: attn1 (Q,K,V,O) + attn2 (Q,O) + 2-linear GELU FFN
        linear_params = num_layers * (6 * hidden_dim * hidden_dim + 2 * hidden_dim * ffn_dim)
        linear_flops_pad = 6.0 * linear_params * aligned_tokens
        linear_flops_active = 6.0 * linear_params * active_tokens
        density = attn_density if attn_density >= 0.0 else 0.0
        # Standard 12 * L * S^2 * D * density for fwd+bwd sparse self-attention
        self_attn_flops = 12.0 * num_layers * (aligned_tokens ** 2) * hidden_dim * density
        cross_attn_flops = 12.0 * num_layers * aligned_tokens * 512.0 * hidden_dim
        return (
            linear_flops_pad + self_attn_flops + cross_attn_flops,
            linear_flops_active + self_attn_flops + cross_attn_flops,
        )

    def train(self):
        """Main training loop - train by steps instead of epochs."""
        logger.info(f"Starting training for {self.config.num_steps} steps...")
        self.transformer.train()

        progress_bar = tqdm(
            total=self.config.num_steps,
            desc="Training",
            disable=(self.config.rank != 0 or getattr(self.config, 'benchmark', False)),
            leave=True,
            dynamic_ncols=True,
            initial=self.step
        )

        benchmark = getattr(self.config, 'benchmark', False)
        bench_warmup = getattr(self.config, 'bench_warmup_steps', 5)
        step_times = []
        data_times = []
        flops_pad_list = []
        flops_active_list = []
        active_tok_list = []
        aligned_tok_list = []
        density_list = []
        clips_list = []

        self.optimizer.zero_grad()
        accumulated_latent_losses = []
        accumulated_action_losses = []
        acc_active_tokens = 0
        acc_aligned_tokens = 0
        acc_flops_pad = 0.0
        acc_flops_active = 0.0
        acc_density = []
        acc_clips = []
        acc_data_time = 0.0
        step_in_accumulation = 0
        step_start_time = None

        while self.step < self.config.num_steps:
            if benchmark and step_in_accumulation == 0:
                if self.step == bench_warmup:
                    torch.cuda.reset_peak_memory_stats(self.device)
                if dist.is_initialized():
                    dist.barrier()
                torch.cuda.synchronize(self.device)
                step_start_time = time.perf_counter()

            data_t0 = time.perf_counter() if benchmark else 0.0
            # Get next batch (handles epoch reset automatically)
            batch = self._get_next_batch()
            if benchmark:
                acc_data_time += time.perf_counter() - data_t0

            losses = self._train_step(batch, step_in_accumulation)

            # Accumulate losses for logging
            accumulated_latent_losses.append(losses['latent_loss'])
            accumulated_action_losses.append(losses['action_loss'])
            if benchmark:
                bm = losses['bench_metrics']
                acc_active_tokens += bm['active_tokens']
                acc_aligned_tokens += bm['aligned_tokens']
                acc_density.append(bm['attn_density'])
                acc_clips.append(bm['num_clips'])
                fp, fa = self._estimate_step_flops(
                    bm['aligned_tokens'], bm['active_tokens'], bm['attn_density']
                )
                acc_flops_pad += fp
                acc_flops_active += fa
            step_in_accumulation += 1

            # Log and checkpoint when optimizer steps
            if losses['should_log']:
                lr = self.lr_scheduler.get_last_lr()[0]

                # Average accumulated losses
                latent_loss_show = dist_mean(torch.stack(accumulated_latent_losses).sum()).detach().cpu().item()
                action_loss_show = dist_mean(torch.stack(accumulated_action_losses).sum()).detach().cpu().item()
                max_latent_loss_show = dist_max(torch.stack(accumulated_latent_losses).sum()).detach().cpu().item()
                max_action_loss_show = dist_max(torch.stack(accumulated_action_losses).sum()).detach().cpu().item()

                torch.cuda.synchronize(self.device)
                if benchmark:
                    if dist.is_initialized():
                        dist.barrier()
                    step_dt = time.perf_counter() - step_start_time
                    mean_active = dist_mean(
                        torch.tensor(float(acc_active_tokens), device=self.device)
                    ).item()
                    mean_aligned = dist_mean(
                        torch.tensor(float(acc_aligned_tokens), device=self.device)
                    ).item()
                    mean_density = dist_mean(
                        torch.tensor(sum(acc_density) / max(1, len(acc_density)), device=self.device)
                    ).item()
                    mean_step_clips = dist_mean(
                        torch.tensor(sum(acc_clips) / max(1, len(acc_clips)), device=self.device)
                    ).item()
                    mean_fp = dist_mean(torch.tensor(acc_flops_pad, device=self.device)).item()
                    mean_fa = dist_mean(torch.tensor(acc_flops_active, device=self.device)).item()
                    peak_alloc_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                    peak_res_gb = torch.cuda.max_memory_reserved(self.device) / (1024 ** 3)
                    total_norm_val = float(losses['total_norm'].item())
                    if not (math.isfinite(latent_loss_show) and math.isfinite(action_loss_show)):
                        logger.warning(
                            f"Non-finite loss at step {self.step}: "
                            f"latent={latent_loss_show}, action={action_loss_show}, grad_norm={total_norm_val}"
                        )
                    if self.step >= bench_warmup:
                        step_times.append(step_dt)
                        data_times.append(acc_data_time)
                        flops_pad_list.append(mean_fp)
                        flops_active_list.append(mean_fa)
                        active_tok_list.append(mean_active)
                        aligned_tok_list.append(mean_aligned)
                        density_list.append(mean_density)
                        clips_list.append(mean_step_clips)
                    if self.config.rank == 0:
                        phase = "WARMUP" if self.step < bench_warmup else "MEASURED"
                        bm = losses['bench_metrics']
                        logger.info(
                            f"[{phase}] step={self.step:03d} dt={step_dt:.4f}s data={acc_data_time:.4f}s "
                            f"tok_act={mean_active:.0f} tok_pad={mean_aligned:.0f} clips={mean_step_clips:.1f} "
                            f"chunk={bm['chunk_size']} win={bm['window_size']} "
                            f"dens={mean_density:.4f} "
                            f"tflops={mean_fp / step_dt / 1e12:.1f} "
                            f"tflops_act={mean_fa / step_dt / 1e12:.1f} "
                            f"loss_v={latent_loss_show:.4f} loss_a={action_loss_show:.4f} "
                            f"gnorm={total_norm_val:.2f} "
                            f"mem={peak_alloc_gb:.1f}/{peak_res_gb:.1f}GB"
                        )

                # Clear accumulated losses
                accumulated_latent_losses = []
                accumulated_action_losses = []
                acc_active_tokens = 0
                acc_aligned_tokens = 0
                acc_flops_pad = 0.0
                acc_flops_active = 0.0
                acc_density = []
                acc_clips = []
                acc_data_time = 0.0
                step_in_accumulation = 0

                if self.config.gc_interval > 0 and self.step % self.config.gc_interval == 0:
                    torch.cuda.empty_cache()
                    gc.collect()

                if self.config.rank == 0:
                    total_norm = losses['total_norm']
                    if not benchmark:
                        progress_bar.n += 1
                        progress_bar.set_postfix({
                            'latent_loss': f'{latent_loss_show:.4f}',
                            'action_loss': f'{action_loss_show:.4f}',
                            'step': self.step,
                            'grad_norm': f'{total_norm.item():.2f}',
                            'lr': f'{lr:.2e}'
                        })
                    if self.config.enable_wandb:
                        self.wandb.log({
                            'loss_metrics/global_avg_video_loss': latent_loss_show,
                            'loss_metrics/global_avg_action_loss': action_loss_show,
                            'loss_metrics/global_max_video_loss': max_latent_loss_show,
                            'loss_metrics/global_max_action_loss': max_action_loss_show,
                            'grad_norm': total_norm.item(),
                            'lr': lr,
                        }, step=self.step)
                
                self.step += 1
                
                if self.config.save_interval > 0 and self.step % self.config.save_interval == 0:
                    if self.config.rank == 0:
                        logger.info(f"Starting save model at step {self.step}")
                    self.save_checkpoint()

            if dist.is_initialized():
                dist.barrier()

        progress_bar.close()
        if benchmark and step_times:
            sorted_dt = sorted(step_times)
            mean_dt = statistics.mean(step_times)
            med_dt = statistics.median(step_times)
            p90_dt = sorted_dt[min(len(sorted_dt) - 1, int(math.ceil(0.9 * len(sorted_dt))) - 1)]
            mean_data_dt = statistics.mean(data_times)
            mean_fp = statistics.mean(flops_pad_list)
            mean_fa = statistics.mean(flops_active_list)
            mean_active = statistics.mean(active_tok_list)
            mean_aligned = statistics.mean(aligned_tok_list)
            mean_density = statistics.mean(density_list)
            mean_clips = statistics.mean(clips_list)
            max_alloc_gb = dist_max(
                torch.tensor(torch.cuda.max_memory_allocated(self.device) / (1024 ** 3), device=self.device)
            ).item()
            max_res_gb = dist_max(
                torch.tensor(torch.cuda.max_memory_reserved(self.device) / (1024 ** 3), device=self.device)
            ).item()
            gbs = self.config.batch_size * self.gradient_accumulation_steps * self.config.world_size
            tflops_pad = (mean_fp / mean_dt) / 1e12
            tflops_act = (mean_fa / mean_dt) / 1e12
            tok_pad_s = mean_aligned / mean_dt
            tok_act_s = mean_active / mean_dt
            pack_mode = getattr(self.config, 'pack_mode', 'native')
            if self.config.rank == 0:
                print(
                    f"UBENCH_METRICS "
                    f"step_time={mean_dt:.6f} "
                    f"step_time_median={med_dt:.6f} "
                    f"step_time_p90={p90_dt:.6f} "
                    f"step_time_min={sorted_dt[0]:.6f} "
                    f"step_time_max={sorted_dt[-1]:.6f} "
                    f"data_time={mean_data_dt:.6f} "
                    f"tflops_per_second_per_chip={tflops_pad:.4f} "
                    f"tflops_active_per_second_per_chip={tflops_act:.4f} "
                    f"tokens_per_second_per_chip={tok_pad_s:.2f} "
                    f"tokens_active_per_second_per_chip={tok_act_s:.2f} "
                    f"peak_mem_alloc_gb={max_alloc_gb:.3f} "
                    f"peak_mem_reserved_gb={max_res_gb:.3f} "
                    f"global_batch_size={gbs} "
                    f"seq_length={int(round(mean_aligned))} "
                    f"active_seq_length_mean={mean_active:.1f} "
                    f"attn_density_mean={mean_density:.5f} "
                    f"clips_per_pack_mean={mean_clips:.2f} "
                    f"measured_steps={len(step_times)} "
                    f"pack_mode={pack_mode} "
                    f"precision=bf16",
                    flush=True,
                )
        logger.info("Training completed!")


def run(args):
    """Main entry point."""
    config = VA_CONFIGS[args.config_name]

    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    init_distributed(world_size, local_rank, rank, timeout_minutes=args.nccl_timeout_min)

    config.rank = rank
    config.local_rank = local_rank
    config.world_size = world_size

    if args.save_root is not None:
        config.save_root = args.save_root
    if args.pretrained_path is not None:
        config.wan22_pretrained_model_name_or_path = os.path.abspath(args.pretrained_path)
    if args.dataset_path is not None:
        config.dataset_path = os.path.abspath(args.dataset_path)
        config.empty_emb_path = os.path.join(config.dataset_path, 'empty_emb.pt')
    if args.num_steps is not None:
        config.num_steps = args.num_steps
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        config.gradient_accumulation_steps = args.grad_accum_steps
    if args.load_worker is not None:
        config.load_worker = args.load_worker
    if args.init_worker is not None:
        config.init_worker = args.init_worker
    if args.save_interval is not None:
        config.save_interval = args.save_interval
    if args.gc_interval is not None:
        config.gc_interval = args.gc_interval
    if args.disable_wandb:
        config.enable_wandb = False
    config.pack_seq_len = args.pack_seq_len
    config.pack_mode = args.pack_mode
    config.parquet_only = (
        args.parquet_only if args.parquet_only is not None else args.benchmark
    )
    config.benchmark = args.benchmark
    config.bench_warmup_steps = args.bench_warmup_steps

    if rank == 0:
        logger.info(f"Using config: {args.config_name}")
        logger.info(
            f"World size: {world_size}, Local rank: {local_rank}, "
            f"pack_seq_len={config.pack_seq_len}, pack_mode={config.pack_mode}, "
            f"parquet_only={config.parquet_only}, benchmark={config.benchmark}"
        )

    try:
        trainer = Trainer(config)
        trainer.train()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    """Parse arguments and run training."""
    parser = argparse.ArgumentParser(description="Train WAN model for robotics")
    parser.add_argument(
        "--config-name",
        type=str,
        default='robotwin_train',
        help="Config name",
    )
    parser.add_argument(
        "--save-root",
        type=str,
        default=None,
        help="Root directory for saving checkpoints",
    )
    parser.add_argument("--pretrained-path", type=str, default=None)
    parser.add_argument("--dataset-path", type=str, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--load-worker", type=int, default=None)
    parser.add_argument("--init-worker", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--gc-interval", type=int, default=None)
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--pack-seq-len", type=int, default=None)
    parser.add_argument(
        "--pack-mode",
        type=str,
        choices=["native", "pack", "pad"],
        default="native",
    )
    parser.add_argument(
        "--parquet-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Only verify parquet data files in LatentLeRobotDataset (defaults to True when --benchmark is set)",
    )
    parser.add_argument("--nccl-timeout-min", type=int, default=30)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--bench-warmup-steps", type=int, default=5)

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    init_logger()
    main()