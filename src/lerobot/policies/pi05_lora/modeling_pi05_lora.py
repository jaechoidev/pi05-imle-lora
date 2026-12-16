"""
PI0.5 model with LoRA adaptation for VLM component.

This variant of PI0.5 applies LoRA to the VLM (PaliGemma) component
for efficient finetuning while keeping the action expert fully trainable.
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
from lerobot.policies.pi05_lora.configuration_pi05_lora import PI05LoRAConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, ACTION


T = builtins.type["PI05LoRAPolicy"]


class PI05LoRAPytorch(PI05Pytorch, PyTorchModelHubMixin):
    """PI0.5 model with LoRA adaptation for VLM."""

    def __init__(self, config: PI05LoRAConfig, lora_config: Optional[LoRAConfig] = None):
        """Initialize PI0.5 with LoRA.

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

        # Freeze VLM base weights, keep LoRA and action expert trainable
        self._setup_trainable_parameters()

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
                    print(f"Replaced {full_name} with LoRA (in={child.in_features}, out={child.out_features})")
            else:
                # Recurse into child modules
                self._replace_with_lora(child, full_name)

    def _setup_trainable_parameters(self):
        """Setup which parameters are trainable."""
        # Count parameters by category
        lora_param_count = 0
        expert_param_count = 0

        # Freeze all parameters first
        for param in self.parameters():
            param.requires_grad = False

        # Unfreeze LoRA parameters in VLM
        for name, param in self.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
                lora_param_count += param.numel()

        # Unfreeze entire action expert (gemma_expert)
        for name, param in self.named_parameters():
            if "gemma_expert" in name:
                param.requires_grad = True
                expert_param_count += param.numel()

        # Print detailed summary
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        print("\n" + "="*50)
        print("Parameter Summary:")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"  - LoRA parameters: {lora_param_count:,}")
        print(f"  - Action expert parameters: {expert_param_count:,}")
        print(f"Trainable percentage: {100 * trainable_params / total_params:.2f}%")
        print("="*50 + "\n")

    def get_optim_params(self) -> List[Dict]:
        """Get optimizer parameter groups with different learning rates.

        Returns:
            List of parameter groups for optimizer.
        """
        # Separate LoRA and action expert parameters
        lora_params = []
        action_expert_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if "lora_" in name:
                lora_params.append(param)
            elif "gemma_expert" in name:
                action_expert_params.append(param)

        # Return parameter groups with potentially different LRs
        param_groups = []

        if lora_params:
            param_groups.append({
                "params": lora_params,
                "name": "lora",
                "lr_scale": 0.5,  # Can use lower LR for LoRA
            })

        if action_expert_params:
            param_groups.append({
                "params": action_expert_params,
                "name": "action_expert",
                "lr_scale": 1.0,  # Full LR for action expert
            })

        return param_groups if param_groups else list(self.parameters())

    def sample_actions(
        self,
        images,
        img_masks,
        tokens,
        masks,
        noise=None,
        num_steps=None,
        **kwargs,
    ):
        """Flow matching inference with timing instrumentation."""
        import time
        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks

        # DEBUG: Track timing
        start_time = time.time()

        if num_steps is None:
            num_steps = self.config.num_inference_steps

        bsize = tokens.shape[0]
        device = tokens.device

        if noise is None:
            actions_shape = (
                bsize,
                self.config.chunk_size,
                self.config.max_action_dim,
            )
            noise = self.sample_noise(actions_shape, device)

        # Embed prefix (images + language)
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, tokens, masks)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        embed_time = time.time() - start_time

        # First VLM forward to cache KV
        vlm_start = time.time()
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        vlm_cache_time = time.time() - vlm_start

        # Iterative denoising
        denoise_start = time.time()
        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time_val = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time_val >= -dt / 2:
            expanded_time = time_val.expand(bsize)

            def denoise_step_partial_call(input_x_t, current_timestep=expanded_time):
                return self.denoise_step(
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    x_t=input_x_t,
                    timestep=current_timestep,
                )

            if self._rtc_enabled():
                inference_delay = kwargs.get("inference_delay")
                prev_chunk_left_over = kwargs.get("prev_chunk_left_over")
                execution_horizon = kwargs.get("execution_horizon")

                v_t = self.rtc_processor.denoise_step(
                    x_t=x_t,
                    prev_chunk_left_over=prev_chunk_left_over,
                    inference_delay=inference_delay,
                    time=time_val,
                    original_denoise_step_partial=denoise_step_partial_call,
                    execution_horizon=execution_horizon,
                )
            else:
                v_t = denoise_step_partial_call(x_t)

            # Euler step
            x_t += dt * v_t

            # Record x_t and v_t after Euler step
            if self.rtc_processor is not None and self.rtc_processor.is_debug_enabled():
                self.rtc_processor.track(time=time_val, x_t=x_t, v_t=v_t)

            time_val += dt

        denoise_time = time.time() - denoise_start
        total_time = time.time() - start_time

        # DEBUG: Print timing breakdown (only once per 100 calls to avoid spam)
        if not hasattr(self, '_timing_counter'):
            self._timing_counter = 0
            self._timing_sum = {'embed': 0, 'vlm_cache': 0, 'denoise': 0, 'total': 0}

        self._timing_counter += 1
        self._timing_sum['embed'] += embed_time
        self._timing_sum['vlm_cache'] += vlm_cache_time
        self._timing_sum['denoise'] += denoise_time
        self._timing_sum['total'] += total_time

        if self._timing_counter % 100 == 0:
            n = self._timing_counter
            print(f"\n[Flow Matching Timing - Avg over {n} calls]")
            print(f"  Embed:           {self._timing_sum['embed']/n*1000:.2f}ms")
            print(f"  VLM (KV cache):  {self._timing_sum['vlm_cache']/n*1000:.2f}ms")
            print(f"  Denoise ({num_steps} steps): {self._timing_sum['denoise']/n*1000:.2f}ms")
            print(f"  TOTAL:           {self._timing_sum['total']/n*1000:.2f}ms\n")

        return x_t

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
            print(f"Warning: Missing non-LoRA keys: {other_missing[:5]}")
        if unexpected_keys:
            print(f"Warning: Unexpected keys: {unexpected_keys[:5]}")

        # Re-setup trainable parameters after loading
        model._setup_trainable_parameters()

        return model


class PI05LoRAPolicy(PI05Policy):
    """PI0.5 Policy with LoRA adaptation for VLM component."""

    config_class = PI05LoRAConfig
    name = "pi05_lora_refactor"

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
        """Forward pass through the model - uses base PI05's flow matching."""
        # Use parent class's preprocessing methods
        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[f"{OBS_LANGUAGE_TOKENS}"], batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        actions = self.prepare_action(batch)

        # Call the underlying model's forward (uses flow matching from PI05)
        loss = self.model.forward(images, img_masks, tokens, masks, actions)

        # Per-element loss from flow matching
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
