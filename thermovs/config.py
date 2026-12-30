"""Configuration management for ThermoVS. All hyperparameters live here."""

from pathlib import Path
from typing import Optional, Literal, Any
from pydantic import BaseModel, Field, field_validator, model_validator
import yaml


class ThermoMolConfig(BaseModel):
    """Module 1: Chemical Foundation Model"""
    d_model: int = 512
    d_ffn: int = 1024
    d_contrastive: int = 256
    num_mpnn_layers: int = 5
    num_se3_layers: int = 12
    num_attn_heads: int = 8
    ffn_embed_dim: int = 2048
    dropout: float = 0.1
    mask_ratio: float = 0.15
    atom_vocab_size: int = 35
    coord_noise_sigmas: list[float] = [0.1, 0.5, 1.0, 2.0]
    contrastive_temperature: float = 0.07
    queue_size: int = 65536
    momentum: float = 0.999
    loss_weights: dict[str, float] = Field(default={
        "masked_atom": 1.0,
        "coord_denoise": 0.5,
        "contrastive": 1.0,
    })

    @field_validator("coord_noise_sigmas")
    @classmethod
    def check_coord_noise_sigmas(cls, v: list[float]) -> list[float]:
        if any(s <= 0 for s in v):
            raise ValueError(f"coord_noise_sigmas must all be > 0, got {v}")
        return v

    @model_validator(mode="after")
    def check_attn_heads(self):
        if self.d_model % self.num_attn_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"num_attn_heads ({self.num_attn_heads})"
            )
        return self


class ThermoPocketConfig(BaseModel):
    """Module 2: Adaptive Protein Encoding"""
    esm_model: str = "esm2_t33_650M_UR50D"
    esm_embed_dim: int = 1280
    d_model: int = 512
    vn_egnn_layers: int = 4
    se3_pocket_layers: int = 4
    pocket_radius: float = 8.0
    top_k_pocket_residues: int = 50
    cutoff: float = 15.0


class ThermoInterfaceConfig(BaseModel):
    """Module 3: SE(3)-Invariant Interface Network"""
    d_model: int = 512
    num_layers: int = 6
    num_heads: int = 8
    num_rbf: int = 32
    r_cutoff: float = 8.0
    lmax: int = 2
    dropout: float = 0.1


class ThermoFlowConfig(BaseModel):
    """Module 4: Flow Matching Ensemble Generator"""
    d_model: int = 512
    num_ipa_blocks: int = 8
    num_points: int = 8
    ode_steps: int = 50
    num_conformers: int = 100
    rmsd_cluster_threshold: float = 1.5
    temperature_k: float = 298.15
    dropout: float = 0.1


class ThermoHeadsConfig(BaseModel):
    """Module 5: Thermodynamic Decomposition & MTL"""
    d_fused: int = 256
    d_shared: int = 256
    num_transformer_layers: int = 2
    num_toxicity_classes: int = 6
    epinet_hidden: int = 128
    epinet_ensemble: int = 10
    task_weights: dict[str, float] = Field(default={
        "dG": 1.0, "dH": 0.3, "TdS": 0.3,
        "physics": 0.5, "selectivity": 0.2,
        "toxicity": 0.1, "uncertainty": 0.05,
    })
    physics_sign_penalty: float = 0.1


class ThermoLearnConfig(BaseModel):
    """Module 6: Meta-Learning & Active Learning"""
    d_task: int = 128
    inner_lr: float = 0.01
    outer_lr: float = 0.001
    n_inner_steps: int = 5
    meta_batch_size: int = 16
    n_meta_epochs: int = 50
    n_support: list[int] = [5, 10, 20, 50]
    acquisition_alpha: float = 0.4
    acquisition_beta: float = 0.3
    acquisition_gamma: float = 0.3
    tta_steps: int = 50
    tta_lr: float = 1e-4

    @model_validator(mode="after")
    def check_acquisition_weights(self):
        total = self.acquisition_alpha + self.acquisition_beta + self.acquisition_gamma
        if abs(total - 1.0) >= 0.01:
            raise ValueError(
                f"acquisition_alpha + acquisition_beta + acquisition_gamma must sum to 1.0, "
                f"got {total}"
            )
        return self


class TargetConfig(BaseModel):
    """Per-target configuration --- config-driven pipeline"""
    name: str
    protein_sequence: str
    protein_structure: Optional[Path] = None
    pocket_residues: Optional[list[int]] = None
    binding_site_center: Optional[list[float]] = None
    data: dict[str, Any] = Field(default_factory=dict)
    training: dict[str, Any] = Field(default_factory=dict)
    screening: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)


class TrainingConfig(BaseModel):
    """Global training hyperparameters"""
    batch_size: int = 256
    gradient_accumulation: int = 16
    learning_rate: float = 2e-4
    warmup_steps: int = 10000
    max_epochs: int = 100
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    optimizer: Literal["adamw"] = "adamw"
    scheduler: Literal["cosine"] = "cosine"
    mixed_precision: Literal["fp16", "bf16", "fp32"] = "bf16"
    num_gpus: int = 6
    eval_every_steps: int = 1000
    save_every_steps: int = 5000
    early_stopping_patience: int = 10

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation


class ThermoVSConfig(BaseModel):
    """Root configuration"""
    thermomol: ThermoMolConfig = Field(default_factory=ThermoMolConfig)
    thermopocket: ThermoPocketConfig = Field(default_factory=ThermoPocketConfig)
    thermointerface: ThermoInterfaceConfig = Field(default_factory=ThermoInterfaceConfig)
    thermoflow: ThermoFlowConfig = Field(default_factory=ThermoFlowConfig)
    thermoheads: ThermoHeadsConfig = Field(default_factory=ThermoHeadsConfig)
    thermolearn: ThermoLearnConfig = Field(default_factory=ThermoLearnConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    target: Optional[TargetConfig] = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ThermoVSConfig":
        try:
            with open(path) as f:
                data = yaml.safe_load(f)
            if data is None:
                data = {}
            return cls(**data)
        except FileNotFoundError:
            raise FileNotFoundError(f"Config file not found: {path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in config file {path}: {e}")

    def to_yaml(self, path: str | Path) -> None:
        try:
            with open(path, "w") as f:
                yaml.safe_dump(self.model_dump(), f, default_flow_style=False)
        except OSError as e:
            raise OSError(f"Failed to write config to {path}: {e}")
