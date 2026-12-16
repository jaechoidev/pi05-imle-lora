"""
Configuration for PI0.5 with LoRA adaptation.

This extends the base PI0.5 configuration with LoRA-specific settings.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config


@PreTrainedConfig.register_subclass("pi05_lora_imle_ae")
@dataclass
class PI05LoRAConfig(PI05Config):
    """Configuration for PI0.5 with LoRA adaptation and RS-IMLE loss."""

    # LoRA configuration
    use_lora: bool = True  # Enable/disable LoRA
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    lora_init_std: float = 0.01
    lora_rslora: bool = False

    # RS-IMLE loss configuration
    imle_num_samples: int = 16  # Number of samples for IMLE matching
    imle_epsilon: float = 0.03  # Epsilon threshold for valid samples

    # Training configuration adjustments for LoRA
    lora_learning_rate_scale: float = 1.0  # Scale LR for LoRA params
    action_expert_learning_rate_scale: float = 1.0  # Scale LR for action expert

    # Whether to apply LoRA to vision tower (usually False)
    lora_vision_tower: bool = False

    # Optimizer settings
    optimizer_lr: float = 1e-4
    optimizer_weight_decay: float = 1e-6
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_grad_clip_norm: float = 1.0

    # Scheduler settings
    scheduler_warmup_steps: int = 500
    scheduler_decay_steps: int = 100000
    scheduler_decay_lr: float = 1e-5  # End LR after decay

    def __post_init__(self):
        """Post-initialization validation."""
        super().__post_init__()

        # Validate LoRA configuration
        if self.lora_rank <= 0:
            raise ValueError(f"lora_rank must be positive, got {self.lora_rank}")

        if self.lora_alpha <= 0:
            raise ValueError(f"lora_alpha must be positive, got {self.lora_alpha}")

        if not 0 <= self.lora_dropout < 1:
            raise ValueError(f"lora_dropout must be in [0, 1), got {self.lora_dropout}")

        if not self.lora_target_modules:
            raise ValueError("lora_target_modules cannot be empty")

    def to_lora_config(self):
        """Convert to LoRAConfig object."""
        from lerobot.common.policies.lora import LoRAConfig

        return LoRAConfig(
            rank=self.lora_rank,
            alpha=self.lora_alpha,
            dropout=self.lora_dropout,
            target_modules=self.lora_target_modules,
            init_std=self.lora_init_std,
            rslora=self.lora_rslora
        )
