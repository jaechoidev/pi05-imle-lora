"""
PI0.5 model with LoRA adaptation for VLM component and IMLE action generation.

This variant of PI0.5 applies LoRA to the VLM (PaliGemma) component
while replacing the action expert with an IMLE-based generator for
efficient finetuning with implicit maximum likelihood estimation.
"""

import builtins
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin

from lerobot.common.policies.lora import LoRAAdapter, LoRAConfig, LoRALinear
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch, PI05Policy
from lerobot.policies.pi05_lora_imle_unet_03.configuration_pi05_lora_imle_unet import PI05LoRAImleUnet03Config as PI05LoRAConfig
from lerobot.policies.pi05_lora_imle_unet_03.imle.model.rs_imle_network import (
    GeneratorConditionalUnet1D,
    SimpleActionGenerator,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, ACTION


T = builtins.type["PI05LoRAPolicy"]


class PI05LoRAPytorch(PI05Pytorch, PyTorchModelHubMixin):
    """PI0.5 model with LoRA adaptation for VLM and optional IMLE action generator."""

    def __init__(self, config: PI05LoRAConfig, lora_config: Optional[LoRAConfig] = None):
        """Initialize PI0.5 with LoRA and optional IMLE.

        Args:
            config: PI0.5 LoRA model configuration.
            lora_config: LoRA configuration. If None, uses config settings.
        """
        super().__init__(config)

        # Use config settings for LoRA if not explicitly provided
        if lora_config is None and hasattr(config, 'lora_rank'):
            lora_config = LoRAConfig(
                rank=config.lora_rank,
                alpha=config.lora_alpha,
                dropout=config.lora_dropout,
                target_modules=config.lora_target_modules,
                init_std=config.lora_init_std,
                rslora=config.lora_rslora
            )
        elif lora_config is None:
            # Default LoRA configuration
            lora_config = LoRAConfig(
                rank=16,
                alpha=32.0,
                dropout=0.05,
                target_modules=[
                    "q_proj", "v_proj", "k_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"
                ],
                init_std=0.01,
                rslora=False
            )

        self.lora_config = lora_config
        self.lora_modules = {}
        self.use_lora = getattr(config, 'use_lora', True)

        # Apply LoRA to VLM component if enabled
        if self.use_lora:
            self._apply_lora()

        # Initialize IMLE action generator
        self._initialize_imle_generator(config)

        # Remove action expert to save VRAM (not used with IMLE)
        self._remove_unused_action_expert()

        # Freeze VLM base weights, keep LoRA and IMLE trainable
        self._setup_trainable_parameters()

    def _initialize_imle_generator(self, config: PI05LoRAConfig):
        """Initialize IMLE action generator network.

        Args:
            config: PI0.5 LoRA configuration with IMLE settings.
        """
        # Get conditioning dimension from VLM output
        # This should match the hidden size of the language model
        paligemma = self.paligemma_with_expert.paligemma
        hidden_size = paligemma.config.text_config.hidden_size
        cond_dim = hidden_size

        # Add token type embedding to help distinguish image/language/state tokens
        # Type 0: image patches, Type 1: language tokens, Type 2: state tokens
        self.token_type_embedding = nn.Embedding(3, hidden_size)

        # Add learnable attention pooling for conditioning
        # This learns to weight important tokens instead of simple averaging
        self.attention_pooling = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Linear(hidden_size // 4, 1)
        )

        # Get action dimension from config
        action_dim = config.max_action_dim
        horizon = config.chunk_size

        if config.imle_network_type == "unet":
            self.imle_generator = GeneratorConditionalUnet1D(
                input_dim=action_dim,
                global_cond_dim=cond_dim,
                down_dims=config.imle_down_dims,
                kernel_size=config.imle_kernel_size,
                n_groups=config.imle_n_groups
            )
        elif config.imle_network_type == "simple":
            self.imle_generator = SimpleActionGenerator(
                state_dim=cond_dim,
                action_dim=action_dim,
                noise_dim=config.imle_noise_dim,
                hidden_dim=config.imle_hidden_dim,
                horizon=horizon,
                n_groups=config.imle_n_groups
            )
        else:
            raise ValueError(f"Unknown IMLE network type: {config.imle_network_type}")

        print(f"\nInitialized IMLE {config.imle_network_type} generator:")
        print(f"  - Action dim: {action_dim}")
        print(f"  - Horizon: {horizon}")
        print(f"  - Conditioning dim: {cond_dim}")
        print(f"  - Noise dim: {config.imle_noise_dim}")

        # Store IMLE config
        self.imle_config = {
            'num_samples': config.imle_num_samples,
            'noise_scale': config.imle_noise_scale,
            'noise_dim': config.imle_noise_dim,
            # Note: temperature not used in hard IMLE (kept in config for future soft-IMLE variants)
        }

    def _remove_unused_action_expert(self):
        """Remove action expert to save VRAM since IMLE uses its own generator.

        The action expert (gemma_expert) is initialized by the parent PI05Pytorch class
        but is not used when IMLE generator is active. Removing it saves significant VRAM:
        - Gemma 300M: ~600MB
        - Gemma 2B: ~4GB
        """
        if hasattr(self.paligemma_with_expert, 'gemma_expert'):
            # Get memory info before deletion
            expert_params = sum(p.numel() for p in self.paligemma_with_expert.gemma_expert.parameters())
            expert_size_mb = expert_params * 2 / (1024**2)  # Assuming bfloat16 (2 bytes per param)

            # Delete the action expert
            del self.paligemma_with_expert.gemma_expert
            self.paligemma_with_expert.gemma_expert = None

            # Also remove action projection layers (not needed for IMLE)
            if hasattr(self, 'action_in_proj'):
                del self.action_in_proj
            if hasattr(self, 'action_out_proj'):
                del self.action_out_proj

            # Clear CUDA cache to free memory immediately
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(f"\n{'='*50}")
            print(f"Removed unused action expert to save VRAM:")
            print(f"  - Parameters freed: {expert_params:,}")
            print(f"  - VRAM saved: ~{expert_size_mb:.1f} MB")
            print(f"{'='*50}\n")

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization (IMLE variant).

        Overrides parent method to skip gemma_expert which has been removed.
        """
        import logging
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        # Note: gemma_expert has been removed in IMLE variants, so we skip it
        logging.info("Enabled gradient checkpointing for PI05LoRAPytorch (IMLE variant)")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing (IMLE variant).

        Overrides parent method to skip gemma_expert which has been removed.
        """
        import logging
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        # Note: gemma_expert has been removed in IMLE variants, so we skip it
        logging.info("Disabled gradient checkpointing for PI05LoRAPytorch (IMLE variant)")

    def _apply_lora(self):
        """Apply LoRA to the VLM component by replacing Linear layers."""
        # Access the PaliGemma model
        paligemma = self.paligemma_with_expert.paligemma

        # Replace Linear layers with LoRALinear in the language model
        # NOTE: Use paligemma.model.language_model (not paligemma.language_model property)
        # because state_dict keys use the full path through .model
        self._replace_with_lora(paligemma.model.language_model, "paligemma.model.language_model")

        print(f"Applied LoRA with rank={self.lora_config.rank}")
        print(f"Target modules: {self.lora_config.target_modules}")

    def _replace_with_lora(self, module: nn.Module, prefix: str = ""):
        """Recursively replace Linear layers with LoRALinear.

        Args:
            module: Module to process
            prefix: Current module path prefix
        """
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name

            # Check if this is a Linear layer we want to replace
            if isinstance(child, nn.Linear):
                # Check if any target module pattern matches
                should_replace = any(
                    target in name for target in self.lora_config.target_modules
                )

                if should_replace:
                    # Create LoRA layer
                    lora_layer = LoRALinear(
                        child.in_features,
                        child.out_features,
                        self.lora_config,
                        base_layer=child
                    )

                    # Replace the module
                    setattr(module, name, lora_layer)
                    self.lora_modules[full_name] = lora_layer
                    # print(f"Replaced {full_name} with LoRA (in={child.in_features}, out={child.out_features})")
            else:
                # Recurse into child modules
                self._replace_with_lora(child, full_name)

    def _setup_trainable_parameters(self):
        """Setup which parameters are trainable."""
        # Count parameters by category
        lora_param_count = 0
        imle_param_count = 0
        attention_param_count = 0
        type_embedding_param_count = 0

        # Freeze all parameters first
        for param in self.parameters():
            param.requires_grad = False

        # Unfreeze LoRA parameters in VLM
        for name, param in self.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
                lora_param_count += param.numel()

        # Unfreeze IMLE generator
        for param in self.imle_generator.parameters():
            param.requires_grad = True
            imle_param_count += param.numel()

        # Unfreeze attention pooling
        for param in self.attention_pooling.parameters():
            param.requires_grad = True
            attention_param_count += param.numel()

        # Unfreeze token type embedding
        for param in self.token_type_embedding.parameters():
            param.requires_grad = True
            type_embedding_param_count += param.numel()

        # Print detailed summary
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        print("\n" + "="*50)
        print("Parameter Summary:")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"  - LoRA parameters: {lora_param_count:,}")
        print(f"  - IMLE generator parameters: {imle_param_count:,}")
        print(f"  - Attention pooling parameters: {attention_param_count:,}")
        print(f"  - Token type embedding parameters: {type_embedding_param_count:,}")
        print(f"Trainable percentage: {100 * trainable_params / total_params:.2f}%")
        print("="*50 + "\n")

    def embed_prefix(
        self, images, img_masks, tokens, masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Override parent embed_prefix to also return token type IDs.

        Returns:
            embs: Concatenated embeddings [B, seq_len, hidden_dim]
            pad_masks: Padding masks
            att_masks: Attention masks
            token_type_ids: Token type IDs [B, seq_len] where:
                - 0 = image patches
                - 1 = language tokens
                - 2 = state tokens (if present)
        """
        import math

        embs = []
        pad_masks = []
        att_masks = []
        token_types = []

        # Process images (same as parent, but track token types)
        for img, img_mask in zip(images, img_masks, strict=True):

            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)
            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

            # Track image token types (type 0)
            token_types.append(
                torch.zeros((bsize, num_img_embs), dtype=torch.long, device=img.device)
            )

        # Process language tokens (same as parent, but track token types)
        def lang_embed_func(tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, tokens)
        embs.append(lang_emb)
        pad_masks.append(masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        # Track language token types (type 1)
        token_types.append(
            torch.ones((bsize, num_lang_embs), dtype=torch.long, device=tokens.device)
        )

        # Concatenate all
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        # Concatenate token types
        token_type_ids = torch.cat(token_types, dim=1)

        return embs, pad_masks, att_masks, token_type_ids

    def get_optim_params(self) -> List[Dict]:
        """Get optimizer parameter groups with different learning rates.

        Returns:
            List of parameter groups for optimizer.
        """
        # Separate LoRA, IMLE, attention pooling, and type embedding parameters
        lora_params = []
        imle_params = list(self.imle_generator.parameters())
        attention_params = list(self.attention_pooling.parameters())
        type_embedding_params = list(self.token_type_embedding.parameters())

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if "lora_" in name:
                lora_params.append(param)

        # Return parameter groups with potentially different LRs
        param_groups = []

        if lora_params:
            param_groups.append({
                "params": lora_params,
                "name": "lora",
                "lr_scale": 0.5,  # Can use lower LR for LoRA
            })

        if imle_params:
            param_groups.append({
                "params": imle_params,
                "name": "imle_generator",
                "lr_scale": 1.0,  # Full LR for IMLE
            })

        if attention_params:
            param_groups.append({
                "params": attention_params,
                "name": "attention_pooling",
                "lr_scale": 1.0,  # Full LR for attention pooling
            })

        if type_embedding_params:
            param_groups.append({
                "params": type_embedding_params,
                "name": "token_type_embedding",
                "lr_scale": 1.0,  # Full LR for type embeddings
            })

        return param_groups if param_groups else list(self.parameters())

    def forward(self, images, img_masks, tokens, masks, actions):
        """Forward pass using IMLE."""
        return self._forward_imle(images, img_masks, tokens, masks, actions)

    def _forward_imle(self, images, img_masks, tokens, masks, actions):
        """IMLE-based forward pass for training.

        Uses implicit maximum likelihood estimation to train the action generator.
        """
        # Get VLM conditioning with token type IDs
        prefix_embs, prefix_pad_masks, prefix_att_masks, token_type_ids = self.embed_prefix(
            images, img_masks, tokens, masks
        )

        # Process prefix through VLM to get conditioning features
        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)

        # Forward through VLM (paligemma) to get conditioning
        (prefix_output, _), _ = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=False,
        )

        # Add token type embeddings to help attention pooling distinguish token types
        type_embeddings = self.token_type_embedding(token_type_ids)  # [B, seq_len, hidden_dim]
        enhanced_output = prefix_output + type_embeddings  # [B, seq_len, hidden_dim]

        # Use learnable attention pooling over sequence for conditioning
        # Compute attention weights for each token
        attention_scores = self.attention_pooling(enhanced_output)  # [B, seq_len, 1]
        attention_weights = torch.softmax(attention_scores, dim=1)  # [B, seq_len, 1]

        # Weighted sum of tokens (use enhanced output with type info)
        cond_features = (enhanced_output * attention_weights).sum(dim=1)  # [B, hidden_dim]

        # Sample multiple noise vectors for IMLE
        batch_size = actions.shape[0]
        num_samples = self.imle_config['num_samples']

        # Repeat conditioning for all samples: [B * num_samples, hidden_dim]
        cond_features_repeated = cond_features.repeat_interleave(num_samples, dim=0)

        # Generate actions using IMLE generator
        # NOTE: Following original IMLE Policy - noise is standard normal N(0,1), no scaling
        if isinstance(self.imle_generator, SimpleActionGenerator):
            # Simple generator: forward(state, noise) -> actions
            noise_dim = self.imle_config['noise_dim']
            noise = torch.randn(
                batch_size * num_samples,
                noise_dim,
                device=actions.device,
                dtype=torch.float32
            )
            predicted_actions = self.imle_generator(cond_features_repeated, noise)
        else:
            # UNet generator: forward(global_cond, sample) -> actions
            # For UNet, noise is action-shaped (B*num_samples, horizon, action_dim)
            noise = torch.randn(
                batch_size * num_samples,
                self.config.chunk_size,
                self.config.max_action_dim,
                device=actions.device,
                dtype=torch.float32
            )
            predicted_actions = self.imle_generator(cond_features_repeated, noise)

        # Reshape: [B, num_samples, horizon, action_dim]
        predicted_actions = predicted_actions.reshape(
            batch_size, num_samples, self.config.chunk_size, -1
        )

        # IMLE loss: Hard nearest-neighbor matching with epsilon filtering
        # Following the original IMLE Policy implementation (RSS 2025)
        # https://github.com/krishanrana/imle_policy

        # Expand ground truth: [B, 1, horizon, action_dim]
        actions_expanded = actions.unsqueeze(1)

        # Flatten for distance computation: [B, 1, horizon*action_dim] and [B, num_samples, horizon*action_dim]
        real_flat = actions.reshape(batch_size, 1, -1)
        fake_flat = predicted_actions.reshape(batch_size, num_samples, -1)

        # Compute Euclidean distances using cdist: [B, num_samples]
        distances = torch.cdist(real_flat, fake_flat).squeeze(1)

        # Epsilon filtering: only consider samples farther than epsilon from ground truth
        # This prevents mode collapse and maintains diversity in the generator
        epsilon = getattr(self.config, 'imle_epsilon', 0.03)
        valid_samples = (distances > epsilon).float()

        # Add penalty to invalid samples (closer than epsilon) so they won't be selected
        # Use distances.max() as a large penalty value
        penalized_distances = distances + (1 - valid_samples) * distances.max()

        # Hard selection: find closest valid sample for each batch item
        min_distances, _ = penalized_distances.min(dim=1)

        # Only compute loss for samples that have at least one valid sample
        valid_real_samples = (min_distances < distances.max()).float()

        if valid_real_samples.sum() > 0:
            loss = (min_distances * valid_real_samples).sum() / valid_real_samples.sum()
        else:
            # All samples are within epsilon - no gradient needed
            loss = torch.tensor(0.0, device=actions.device)

        # Return scalar loss (NOT expanded - that would multiply the loss by chunk_size * action_dim!)
        return loss

    @torch.no_grad()
    def sample_actions(self, images, img_masks, tokens, masks):
        """Sample actions using IMLE."""
        return self._sample_actions_imle(images, img_masks, tokens, masks)

    @torch.no_grad()
    def _sample_actions_imle(self, images, img_masks, tokens, masks):
        """IMLE-based action sampling for inference."""
        import time

        # DEBUG: Track timing
        start_time = time.time()

        # Get VLM conditioning with token type IDs
        prefix_embs, prefix_pad_masks, prefix_att_masks, token_type_ids = self.embed_prefix(
            images, img_masks, tokens, masks
        )
        embed_time = time.time() - start_time

        # Process prefix through VLM
        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)

        # Forward through VLM to get conditioning
        vlm_start = time.time()
        (prefix_output, _), _ = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=False,
        )
        vlm_time = time.time() - vlm_start

        # Add token type embeddings (same as training)
        pool_start = time.time()
        type_embeddings = self.token_type_embedding(token_type_ids)  # [B, seq_len, hidden_dim]
        enhanced_output = prefix_output + type_embeddings  # [B, seq_len, hidden_dim]

        # Use learnable attention pooling for conditioning (same as training)
        attention_scores = self.attention_pooling(enhanced_output)  # [B, seq_len, 1]
        attention_weights = torch.softmax(attention_scores, dim=1)  # [B, seq_len, 1]
        cond_features = (enhanced_output * attention_weights).sum(dim=1)  # [B, hidden_dim]
        pool_time = time.time() - pool_start

        # Sample noise (standard normal, matching training)
        batch_size = tokens.shape[0]

        # Generate actions using IMLE generator
        # NOTE: Following original IMLE Policy - noise is standard normal N(0,1), no scaling
        gen_start = time.time()
        if isinstance(self.imle_generator, SimpleActionGenerator):
            # Simple generator: forward(state, noise) -> actions
            noise_dim = self.imle_config['noise_dim']
            noise = torch.randn(batch_size, noise_dim, device=tokens.device, dtype=torch.float32)
            actions = self.imle_generator(cond_features, noise)
        else:
            # UNet generator: forward(global_cond, sample) -> actions
            # For UNet, noise is action-shaped (B, horizon, action_dim)
            noise = torch.randn(
                batch_size,
                self.config.chunk_size,
                self.config.max_action_dim,
                device=tokens.device,
                dtype=torch.float32
            )
            actions = self.imle_generator(cond_features, noise)
        gen_time = time.time() - gen_start

        total_time = time.time() - start_time

        # DEBUG: Print timing breakdown (only once per 100 calls to avoid spam)
        if not hasattr(self, '_timing_counter'):
            self._timing_counter = 0
            self._timing_sum = {'embed': 0, 'vlm': 0, 'pool': 0, 'gen': 0, 'total': 0}

        self._timing_counter += 1
        self._timing_sum['embed'] += embed_time
        self._timing_sum['vlm'] += vlm_time
        self._timing_sum['pool'] += pool_time
        self._timing_sum['gen'] += gen_time
        self._timing_sum['total'] += total_time

        if self._timing_counter % 100 == 0:
            n = self._timing_counter
            print(f"\n[IMLE-UNet-03 Timing - Avg over {n} calls]")
            print(f"  Embed:     {self._timing_sum['embed']/n*1000:.2f}ms")
            print(f"  VLM:       {self._timing_sum['vlm']/n*1000:.2f}ms")
            print(f"  Pool:      {self._timing_sum['pool']/n*1000:.2f}ms")
            print(f"  Generator: {self._timing_sum['gen']/n*1000:.2f}ms")
            print(f"  TOTAL:     {self._timing_sum['total']/n*1000:.2f}ms\n")

        return actions

    def save_lora_weights(self, save_path: Path):
        """Save only the LoRA weights.

        Args:
            save_path: Path to save LoRA weights.
        """
        lora_state_dict = {}
        for name, param in self.state_dict().items():
            if "lora_" in name:
                lora_state_dict[name] = param

        torch.save(lora_state_dict, save_path)
        print(f"Saved {len(lora_state_dict)} LoRA weights to {save_path}")

    def load_lora_weights(self, load_path: Path, strict: bool = False):
        """Load LoRA weights.

        Args:
            load_path: Path to LoRA weights.
            strict: Whether to enforce strict loading.
        """
        lora_state_dict = torch.load(load_path, map_location="cpu")

        # Load only LoRA weights
        model_state = self.state_dict()
        for key, value in lora_state_dict.items():
            if key in model_state and "lora_" in key:
                model_state[key] = value

        self.load_state_dict(model_state, strict=False)
        print(f"Loaded {len(lora_state_dict)} LoRA weights from {load_path}")

    def merge_and_save(self, save_path: Path):
        """Merge LoRA weights into base model and save.

        This creates a standard PI0.5 model without LoRA overhead.

        Args:
            save_path: Path to save merged model.
        """
        # Merge LoRA weights into base layers
        for name, module in self.named_modules():
            if isinstance(module, LoRALinear):
                module.merge_weights()

        # Save the entire model
        torch.save(self.state_dict(), save_path)
        print(f"Saved merged model to {save_path}")

        # Unmerge for continued training if needed
        for name, module in self.named_modules():
            if isinstance(module, LoRALinear):
                module.unmerge_weights()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        lora_config: Optional[LoRAConfig] = None,
        **kwargs
    ):
        """Load a pretrained PI0.5 model and add LoRA.

        Args:
            pretrained_model_name_or_path: Model identifier or path.
            lora_config: LoRA configuration.
            **kwargs: Additional arguments for model loading.

        Returns:
            PI0.5 model with LoRA.
        """
        # First load the base PI0.5 model
        config = PI05Config.from_pretrained(pretrained_model_name_or_path)

        # Create model with LoRA
        model = cls(config, lora_config)

        # Load pretrained weights
        if Path(pretrained_model_name_or_path).exists():
            checkpoint = torch.load(
                Path(pretrained_model_name_or_path) / "model.safetensors",
                map_location="cpu"
            )
        else:
            # Load from HuggingFace hub
            from huggingface_hub import hf_hub_download
            checkpoint_path = hf_hub_download(
                repo_id=pretrained_model_name_or_path,
                filename="model.safetensors"
            )
            checkpoint = torch.load(checkpoint_path, map_location="cpu")

        # Load weights (will ignore missing LoRA weights)
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)

        # Filter expected missing keys (LoRA weights)
        lora_missing = [k for k in missing_keys if "lora_" in k]
        other_missing = [k for k in missing_keys if "lora_" not in k]

        if lora_missing:
            print(f"Initialized {len(lora_missing)} new LoRA parameters")
        if other_missing:
            # Check if IMLE generator weights are missing
            imle_missing = [k for k in other_missing if "imle_generator" in k]

            if imle_missing:
                # print(f"IMLE generator not found in checkpoint ({len(imle_missing)} keys)")
                # Re-initialize IMLE generator with proper weights
                if hasattr(model, 'imle_generator') and hasattr(model.imle_generator, '_initialize_weights'):
                    print("Re-initializing IMLE generator with Xavier initialization")
                    model.imle_generator._initialize_weights()
            if other_missing:
                print(f"Warning: Missing non-LoRA keys: {other_missing[:5]}")
        if unexpected_keys:
            print(f"Warning: Unexpected keys: {unexpected_keys[:5]}")

        # Re-setup trainable parameters after loading
        model._setup_trainable_parameters()

        return model

    def get_action_stats(self) -> Dict[str, torch.Tensor]:
        """Get statistics about action predictions."""
        # This is useful for debugging IMLE training
        stats = {}

        if hasattr(self, "_last_action_pred"):
            stats["action_mean"] = self._last_action_pred.mean()
            stats["action_std"] = self._last_action_pred.std()
            stats["action_min"] = self._last_action_pred.min()
            stats["action_max"] = self._last_action_pred.max()

        return stats


class PI05LoRAPolicy(PI05Policy):
    """PI0.5 Policy with LoRA adaptation for VLM component."""

    config_class = PI05LoRAConfig
    name = "pi05_lora_imle_unet_03"

    def __init__(
        self,
        config: PI05LoRAConfig,
        dataset_stats: Optional[Dict] = None,
    ):
        """
        Initialize PI0.5 LoRA policy.

        Args:
            config: Policy configuration class instance.
            dataset_stats: Dataset statistics for normalization.
        """
        # Don't call parent __init__ as we need to replace the model
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config

        # Store dataset stats if provided
        self.dataset_stats = dataset_stats if dataset_stats is not None else {}

        # Initialize the RTC processor (needed for PI05)
        self.init_rtc_processor()

        # Create LoRA config from the policy config
        lora_config = config.to_lora_config()

        # Initialize the PI05 model with LoRA
        self.model = PI05LoRAPytorch(config, lora_config)

        # Set up RTC processor for the model
        self.model.rtc_processor = self.rtc_processor

        # Enable gradient checkpointing if requested
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        self.model.to(config.device)
        self.reset()

        # Print LoRA information
        print(f"Initialized PI0.5 with LoRA (rank={lora_config.rank})")
        LoRAAdapter.print_trainable_parameters(self.model)

    def forward(self, batch: Dict) -> tuple[torch.Tensor, Dict]:
        """Forward pass through the model - same as PI05Policy."""
        # Use parent class's preprocessing methods
        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[f"{OBS_LANGUAGE_TOKENS}"], batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        actions = self.prepare_action(batch)

        # Call the underlying model's forward with proper arguments
        loss = self.model.forward(images, img_masks, tokens, masks, actions)

        # For IMLE, loss is already a scalar. For flow matching, it would be per-element
        if loss.ndim == 0:  # Scalar loss (IMLE)
            loss_dict = {
                "loss": loss.item(),
            }
        else:  # Per-element loss (flow matching)
            # Truncate losses to actual action dimensions
            original_action_dim = self.config.output_features[ACTION].shape[0]
            loss = loss[:, :, :original_action_dim]

            loss_dict = {
                "loss": loss.mean().item(),
                "loss_per_dim": loss.mean(dim=[0, 1]).detach().cpu().numpy().tolist(),
            }
            loss = loss.mean()

        return loss, loss_dict

    def get_optim_params(self) -> Dict:
        """Get optimizer parameters with proper grouping for LoRA."""
        return self.model.get_optim_params()

    @classmethod
    def from_pretrained(
        cls: builtins.type[T],
        pretrained_name_or_path: str | Path,
        *,
        config: PreTrainedConfig | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        strict: bool = False,  # Set to False for LoRA
        **kwargs,
    ) -> T:
        """Load a pretrained PI0.5 model and add LoRA."""
        print(
            "Loading PI0.5 with LoRA adaptation.\n"
            "VLM will use LoRA, action expert will be fully trainable.\n"
        )

        if pretrained_name_or_path is None:
            raise ValueError("pretrained_name_or_path is required")

        # Use provided config if available, otherwise create default config
        if config is None:
            # Try to load config from the pretrained path
            try:
                config = PI05LoRAConfig.from_pretrained(
                    pretrained_name_or_path=pretrained_name_or_path,
                    force_download=force_download,
                    resume_download=resume_download,
                    proxies=proxies,
                    token=token,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    revision=revision,
                    **kwargs,
                )
            except:
                # If no LoRA config exists, create one from base PI05 config
                base_config = PI05Config.from_pretrained(
                    pretrained_name_or_path=pretrained_name_or_path,
                    force_download=force_download,
                    resume_download=resume_download,
                    proxies=proxies,
                    token=token,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    revision=revision,
                    **kwargs,
                )
                # Convert to LoRA config
                config = PI05LoRAConfig(**base_config.__dict__)

        # Initialize model with LoRA
        model = cls(config, **kwargs)

        # Load pretrained weights (base model only, LoRA will be initialized)
        try:
            # Check if it's a local path first
            pretrained_path = Path(pretrained_name_or_path)
            if pretrained_path.exists():
                # Local path - try safetensors first, then pytorch
                safetensors_path = pretrained_path / "model.safetensors"
                pytorch_path = pretrained_path / "pytorch_model.bin"

                if safetensors_path.exists():
                    from safetensors.torch import load_file
                    original_state_dict = load_file(str(safetensors_path))
                    print(f"✓ Loaded state dict from {safetensors_path}")
                elif pytorch_path.exists():
                    original_state_dict = torch.load(str(pytorch_path), map_location="cpu")
                    print(f"✓ Loaded state dict from {pytorch_path}")
                else:
                    raise FileNotFoundError(f"No model weights found in {pretrained_path}")
            else:
                # HuggingFace Hub path
                from transformers.utils import cached_file

                # Try safetensors first
                try:
                    resolved_file = cached_file(
                        pretrained_name_or_path,
                        "model.safetensors",
                        cache_dir=cache_dir,
                        force_download=force_download,
                        resume_download=resume_download,
                        proxies=proxies,
                        token=token,
                        revision=revision,
                        local_files_only=local_files_only,
                    )
                    from safetensors.torch import load_file
                    original_state_dict = load_file(resolved_file)
                    print("✓ Loaded state dict from model.safetensors")
                except:
                    # Try pytorch format
                    resolved_file = cached_file(
                        pretrained_name_or_path,
                        "pytorch_model.bin",
                        cache_dir=cache_dir,
                        force_download=force_download,
                        resume_download=resume_download,
                        proxies=proxies,
                        token=token,
                        revision=revision,
                        local_files_only=local_files_only,
                    )
                    original_state_dict = torch.load(resolved_file, map_location="cpu")
                    print("✓ Loaded state dict from pytorch_model.bin")

            # Fix and remap keys
            fixed_state_dict = model._fix_pytorch_state_dict_keys(original_state_dict, model.config)

            # Add "model." prefix for keys that don't have it
            remapped_state_dict = {}
            for key, value in fixed_state_dict.items():
                if not key.startswith("model."):
                    new_key = f"model.{key}"
                    remapped_state_dict[new_key] = value
                else:
                    remapped_state_dict[key] = value

            # Remap keys for LoRA modules: q_proj.weight -> q_proj.base_layer.weight
            # This is needed because LoRALinear wraps the original Linear in base_layer
            # IMPORTANT: Only remap keys in paligemma.model.language_model (where LoRA is applied)
            # NOT in vision_tower or gemma_expert
            if model.model.use_lora:
                lora_remapped = {}
                lora_target_modules = model.model.lora_config.target_modules
                for key, value in remapped_state_dict.items():
                    new_key = key
                    # Only apply base_layer remapping for language_model keys (where LoRA is applied)
                    if "paligemma.model.language_model" in key:
                        for target in lora_target_modules:
                            # Match patterns like "q_proj.weight" or "q_proj.bias"
                            if f".{target}.weight" in key or f".{target}.bias" in key:
                                # Insert "base_layer" before "weight" or "bias"
                                if ".weight" in key:
                                    new_key = key.replace(f".{target}.weight", f".{target}.base_layer.weight")
                                elif ".bias" in key:
                                    new_key = key.replace(f".{target}.bias", f".{target}.base_layer.bias")
                                break
                    lora_remapped[new_key] = value
                remapped_state_dict = lora_remapped

            # Handle shared tensors: embed_tokens and lm_head share weights in original checkpoint
            # But they are stored as separate keys in our model. Copy lm_head to embed_tokens if missing.
            embed_tokens_key = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
            lm_head_key = "model.paligemma_with_expert.paligemma.lm_head.weight"
            if embed_tokens_key not in remapped_state_dict and lm_head_key in remapped_state_dict:
                remapped_state_dict[embed_tokens_key] = remapped_state_dict[lm_head_key]

            # Load with strict=False to ignore missing LoRA weights
            missing_keys, unexpected_keys = model.load_state_dict(remapped_state_dict, strict=False)

            # Filter out expected missing keys (LoRA weights)
            lora_missing = [k for k in missing_keys if "lora_" in k]
            other_missing = [k for k in missing_keys if "lora_" not in k]

            if lora_missing:
                print(f"Initialized {len(lora_missing)} LoRA parameters")
            if other_missing:
                # Check if IMLE generator weights are missing
                imle_missing = [k for k in other_missing if "imle_generator" in k]

                # IMLE generator is in model.model (PI05LoRAPytorch), not model (PI05LoRAPolicy)
                actual_model = model.model if hasattr(model, 'model') else model

                if imle_missing:
                    # print(f"IMLE generator not found in checkpoint ({len(imle_missing)} keys)")
                    # Re-initialize IMLE generator with proper weights
                    if hasattr(actual_model, 'imle_generator') and hasattr(actual_model.imle_generator, '_initialize_weights'):
                        print("Re-initializing IMLE generator with Xavier initialization")
                        actual_model.imle_generator._initialize_weights()
                print(f"Warning: Missing non-LoRA keys: {other_missing[:5]}")

            print("Model loaded successfully with LoRA adaptation!")

        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}")
            import traceback
            traceback.print_exc()
            print("Using randomly initialized model")

        return model

    def save_pretrained(
        self,
        save_directory: str | Path,
        push_to_hub: bool = False,
        **kwargs,
    ):
        """Save the model with LoRA weights."""
        from safetensors.torch import save_file

        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        # Save configuration
        self.config.save_pretrained(save_directory)

        # Get state dict and add "model." prefix to match original checkpoint format
        # This is necessary because from_pretrained expects keys like "model.xxx"
        # Move to CPU first to free GPU memory before cloning
        state_dict = self.model.state_dict()
        prefixed_state_dict = {f"model.{k}": v.cpu().clone() for k, v in state_dict.items()}

        # Save full model state in safetensors format with correct key prefix
        save_file(prefixed_state_dict, save_directory / "model.safetensors")

        # Also save in pytorch format for compatibility (with prefix)
        torch.save(prefixed_state_dict, save_directory / "pytorch_model.bin")

        # Clear the CPU state dict to free memory
        del prefixed_state_dict
        del state_dict
        torch.cuda.empty_cache()

        # Also save LoRA weights separately
        self.model.save_lora_weights(save_directory / "lora_weights.pt")

        print(f"Model saved to {save_directory}")

        if push_to_hub:
            # TODO: Implement hub upload
            print("Hub upload not yet implemented for LoRA models")
