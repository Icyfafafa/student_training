"""Load an unquantized student and manage a single portable LoRA adapter."""

import json
import math
import platform
import re
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from student.encode import MODEL, REVISION

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import PreTrainedModel


_DTYPES = ("float32", "bfloat16", "float16")
_METADATA = "student_adapter.json"


@dataclass(frozen=True)
class BaseModelConfig:
    model_id: str = MODEL
    revision: str = REVISION
    local_dir: str | Path | None = None
    device: str = "cpu"
    dtype: str = "float32"
    gradient_checkpointing: bool = False
    local_files_only: bool = False

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?", self.model_id,
        ):
            raise ValueError("model_id must be a canonical Hub identifier; use local_dir for local paths")
        if not isinstance(self.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("revision must be a pinned 40-character lowercase commit hash")
        if not isinstance(self.device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", self.device):
            raise ValueError("device must be cpu, cuda, or cuda:<index>")
        if self.dtype not in _DTYPES:
            raise ValueError(f"Unsupported model dtype: {self.dtype!r}. Choose from {_DTYPES}")


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 4
    alpha: int = 8
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    target_layers: tuple[int, ...] | None = None
    initialization: str = "standard"
    bias: str = "none"
    adapter_dtype: str = "float32"

    def __post_init__(self):
        for label, value in (("rank", self.rank), ("alpha", self.alpha)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{label} must be a positive integer")
        if not isinstance(self.dropout, (int, float)) or isinstance(self.dropout, bool) or not (
            math.isfinite(self.dropout) and 0 <= self.dropout < 1
        ):
            raise ValueError("dropout must be in [0, 1)")
        modules = self.target_modules
        if not isinstance(modules, (list, tuple)) or not modules or any(
            not isinstance(name, str) or not name.isidentifier() for name in modules
        ) or len(set(modules)) != len(modules):
            raise ValueError("target_modules must contain unique linear projection names")
        object.__setattr__(self, "target_modules", tuple(modules))
        layers = self.target_layers
        if layers is not None:
            if not isinstance(layers, (list, tuple)) or not layers or any(
                type(layer) is not int or layer < 0 for layer in layers
            ) or len(set(layers)) != len(layers):
                raise ValueError("target_layers must contain unique non-negative layer indices, or be None")
            object.__setattr__(self, "target_layers", tuple(layers))
        if self.initialization not in ("standard", "gaussian", "random"):
            raise ValueError("Supported adapter initializations: standard, gaussian, random")
        if self.bias not in ("none", "all"):
            raise ValueError("Supported checkpoint-safe bias settings: none, all")
        if self.adapter_dtype not in _DTYPES:
            raise ValueError(f"Unsupported adapter dtype: {self.adapter_dtype!r}. Choose from {_DTYPES}")


@dataclass
class Student:
    """One loaded model and its adapter provenance. Keep this object across rounds."""

    model: "PreTrainedModel | PeftModel"
    base: BaseModelConfig
    _inference_cache: bool
    lora: LoRAConfig | None = None
    initialization_seed: int | None = None
    resolved_layers: tuple[int, ...] = ()


def _check_dtype(device, dtype):
    import torch

    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count()):
            raise ValueError(f"CUDA device {device} is unavailable")
        if dtype == "bfloat16" and torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError(f"{device} does not support native BF16; choose float16 or float32 explicitly")


def load_base_model(config: BaseModelConfig = BaseModelConfig(), *, training: bool = False) -> Student:
    """Load one frozen, non-quantized base on the configured device."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    device = torch.device(config.device)
    _check_dtype(device, config.dtype)
    source = config.model_id
    kwargs = {"trust_remote_code": False, "local_files_only": config.local_files_only}
    if config.local_dir is None:
        if Path(source).is_dir():
            raise ValueError("model_id resolves to a local directory; specify it explicitly with local_dir")
        kwargs["revision"] = config.revision
    else:
        path = Path(config.local_dir)
        if not path.is_dir():
            raise FileNotFoundError(f"Local base model directory not found: {path}")
        if (path / "adapter_config.json").exists():
            raise ValueError(f"Expected a base model directory, got an adapter checkpoint: {path}")
        source = str(path)
        kwargs["local_files_only"] = True
    model_config = AutoConfig.from_pretrained(source, **kwargs)
    if getattr(model_config, "quantization_config", None) is not None:
        raise ValueError("A quantized base model is unsupported")
    model, loading = AutoModelForCausalLM.from_pretrained(
        source, config=model_config, dtype=getattr(torch, config.dtype), device_map={"": str(device)},
        output_loading_info=True, **kwargs,
    )
    problems = {key: loading[key] for key in ("missing_keys", "mismatched_keys", "error_msgs") if loading.get(key)}
    if problems:
        raise ValueError(f"Incomplete base weights from {source}: {problems}")
    student = Student(model, config, getattr(model.config, "use_cache", True))
    set_mode(student, training=training)
    return student


def _adapter_parameter(name):
    return ".lora_A." in name or ".lora_B." in name


def _trainable(student, name):
    return student.lora is not None and (
        _adapter_parameter(name) or (student.lora.bias == "all" and name.endswith(".bias"))
    )


def set_mode(student: Student, *, training: bool) -> None:
    """Change mode in place without replacing the base, adapter or parameters."""
    model = student.model
    if student.lora is not None:
        model.peft_config["default"].inference_mode = not training
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(training and _trainable(student, name))
    checkpointing = training and student.base.gradient_checkpointing
    backbone = model.get_base_model() if student.lora is not None else model
    if checkpointing:
        if not backbone.supports_gradient_checkpointing:
            raise ValueError("This base model does not support gradient checkpointing")
        if not backbone.is_gradient_checkpointing:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif backbone.is_gradient_checkpointing:
        backbone.gradient_checkpointing_disable()
    backbone.config.use_cache = False if training else student._inference_cache
    model.train(training)


def _targets(model, config):
    from torch import nn

    n_layers = getattr(model.config, "num_hidden_layers", None)
    if type(n_layers) is not int or n_layers < 1:
        raise ValueError("Expected a decoder with num_hidden_layers and layers.<index> projections")
    layers = tuple(range(n_layers)) if config.target_layers is None else config.target_layers
    if max(layers) >= n_layers:
        raise ValueError(f"target_layers {layers} exceeds the model's layer indices 0–{n_layers - 1}")
    projections = {}
    for path, module in model.named_modules():
        parts = path.split(".")
        if "layers" not in parts or parts[-1] not in config.target_modules:
            continue
        layer = parts[parts.index("layers") + 1]
        if not layer.isdigit() or int(layer) not in layers:
            continue
        key = (int(layer), parts[-1])
        if key in projections or not isinstance(module, nn.Linear):
            raise ValueError(f"Expected a unique unquantized linear projection for {path}")
        projections[key] = module
    missing = [(layer, name) for layer in layers for name in config.target_modules if (layer, name) not in projections]
    if missing:
        raise ValueError(f"Missing target projections (layer, name): {missing}")
    count = config.rank * sum(m.in_features + m.out_features for m in projections.values())
    return layers, count


def attach_lora(student: Student, config: LoRAConfig = LoRAConfig(), *, seed: int = 0,
                training: bool = True) -> Student:
    """Attach one adapter to a fresh base, with reproducible RNG isolated from callers."""
    import torch
    from peft import LoraConfig as PeftLoraConfig, get_peft_model

    if student.lora is not None:
        raise ValueError("This student already has an adapter; reuse it or load a fresh base")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an integer in [0, 2**64)")
    layers, expected_count = _targets(student.model, config)
    device = next(student.model.parameters()).device
    _check_dtype(device, config.adapter_dtype)
    peft_config = PeftLoraConfig(
        task_type="CAUSAL_LM", r=config.rank, lora_alpha=config.alpha, lora_dropout=config.dropout,
        target_modules=list(config.target_modules), layers_to_transform=list(layers), layers_pattern="layers",
        init_lora_weights={"standard": True, "gaussian": "gaussian", "random": False}[config.initialization],
        bias=config.bias, use_rslora=False,
    )
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        model = get_peft_model(student.model, peft_config, autocast_adapter_dtype=False)
    adapter_dtype = getattr(torch, config.adapter_dtype)
    count = 0
    for name, parameter in model.named_parameters():
        if _adapter_parameter(name):
            parameter.data = parameter.data.to(dtype=adapter_dtype)
            count += parameter.numel()
    if count != expected_count:
        raise RuntimeError(f"PEFT created {count} LoRA parameters, expected {expected_count}")
    peft_config.base_model_name_or_path = student.base.model_id
    peft_config.revision = student.base.revision
    student.model, student.lora = model, config
    student.initialization_seed, student.resolved_layers = seed, layers
    set_mode(student, training=training)
    return student


def create_student(base: BaseModelConfig = BaseModelConfig(), lora: LoRAConfig = LoRAConfig(), *,
                   seed: int = 0, training: bool = True) -> Student:
    """Start an independent run with its own fresh base and adapter."""
    return attach_lora(load_base_model(base), lora, seed=seed, training=training)


def diagnostics(student: Student) -> dict:
    """Inspect counts, freeze policy and placement without copying parameters."""
    named = list(student.model.named_parameters())
    total = sum(p.numel() for _, p in named)
    trainable = [(name, p) for name, p in named if p.requires_grad]
    trainable_count = sum(p.numel() for _, p in trainable)
    mismatches = [name for name, p in named if p.requires_grad != (student.model.training and _trainable(student, name))]
    return {
        "total_parameters": total,
        "base_parameters": sum(p.numel() for name, p in named if not _adapter_parameter(name)),
        "adapter_parameters": sum(p.numel() for name, p in named if _adapter_parameter(name)),
        "trainable_parameters": trainable_count,
        "trainable_when_training": sum(p.numel() for name, p in named if _trainable(student, name)),
        "trainable_percent": 100 * trainable_count / total,
        "trainable_names": [name for name, _ in trainable],
        "frozen_parameters_valid": not mismatches,
        "freeze_mismatches": mismatches,
        "model_dtypes": sorted({str(p.dtype) for name, p in named if not _adapter_parameter(name)}),
        "adapter_dtypes": sorted({str(p.dtype) for name, p in named if _adapter_parameter(name)}),
        "devices": sorted({str(p.device) for _, p in named}),
        "lora": None if student.lora is None else {**asdict(student.lora), "resolved_layers": student.resolved_layers},
        "max_position_embeddings": getattr(student.model.config, "max_position_embeddings", None),
        "use_cache": student.model.config.use_cache,
    }


def save_adapter(student: Student, destination: str | Path) -> Path:
    """Publish a new adapter-only checkpoint, with portable base identity metadata."""
    if student.lora is None:
        raise ValueError("Cannot save an adapter before attaching LoRA")
    path = Path(destination)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Adapter destination already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    info = diagnostics(student)
    metadata = {
        "format_version": 1, "base_model_id": student.base.model_id, "revision": student.base.revision,
        "model_dtype": student.base.dtype, "lora": asdict(student.lora),
        "model_dtypes": info["model_dtypes"], "adapter_dtypes": info["adapter_dtypes"],
        "resolved_layers": student.resolved_layers, "initialization_seed": student.initialization_seed,
        "trainable_parameters": info["trainable_parameters"], "adapter_parameters": info["adapter_parameters"],
        "trainable_when_training": info["trainable_when_training"],
        "versions": {"python": platform.python_version(), **{
            key: version(key) for key in ("torch", "transformers", "peft", "accelerate", "safetensors")
        }},
    }
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "checkpoint"
        student.model.save_pretrained(staged, safe_serialization=True, save_embedding_layers=False)
        (staged / _METADATA).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Adapter destination already exists: {path}")
        staged.rename(path)
    return path


def load_adapter(source: str | Path, *, base: BaseModelConfig | None = None, training: bool = False) -> Student:
    """Restore a Module 3 adapter onto a fresh base, with no optimizer or RNG state."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    path = Path(source)
    metadata = json.loads((path / _METADATA).read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported student adapter metadata format")
    identity = (metadata["base_model_id"], metadata["revision"])
    if base is None:
        base = BaseModelConfig(*identity, dtype=metadata["model_dtype"])
    elif (base.model_id, base.revision) != identity:
        raise ValueError(f"Adapter requires {identity[0]}@{identity[1]}")

    lora = LoRAConfig(**metadata["lora"])
    stored_config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    if (stored_config.get("base_model_name_or_path"), stored_config.get("revision")) != identity:
        raise ValueError("PEFT configuration does not match the checkpoint base model identity")
    weights = load_file(path / "adapter_model.safetensors", device="cpu")
    # Set adapter dtype before copying weights, so FP32 weights never round-trip through a half-precision base.
    student = create_student(base, lora, seed=metadata["initialization_seed"], training=training)
    if list(student.resolved_layers) != metadata["resolved_layers"]:
        raise ValueError("Checkpoint layer selection does not match the supplied base model")
    config = student.model.peft_config["default"].to_dict()
    for key in ("peft_type", "task_type", "r", "lora_alpha", "lora_dropout", "layers_to_transform",
                "layers_pattern", "init_lora_weights", "bias", "use_rslora", "use_dora"):
        if stored_config.get(key) != config[key]:
            raise ValueError(f"Checkpoint PEFT configuration mismatch: {key}")
    if set(stored_config.get("target_modules") or ()) != set(lora.target_modules):
        raise ValueError("Checkpoint target_modules do not match adapter metadata")
    expected = get_peft_model_state_dict(student.model, save_embedding_layers=False)
    if weights.keys() != expected.keys() or any(weights[k].shape != expected[k].shape for k in expected):
        raise ValueError("Checkpoint adapter tensor names or shapes do not match the model")
    if any(weights[k].dtype != expected[k].dtype for k in expected if _adapter_parameter(k)):
        raise ValueError("Checkpoint LoRA tensor dtype does not match adapter metadata")
    set_peft_model_state_dict(student.model, weights)
    return student
