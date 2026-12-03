"""Execution-provider selection and DirectML-safe session construction.

Every ONNX Runtime session in the project must go through this module so
that:

* one place decides which accelerator a backend alias maps to;
* AMD GPUs never get routed to CUDA;
* DirectML sessions are created with the options it requires
  (``enable_mem_pattern = False``, ``ORT_SEQUENTIAL``) and their ``Run``
  calls are serialized;
* a silent CPU fallback is detected instead of being accepted.

DirectML reference:
https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html
"""
from __future__ import annotations

import importlib.metadata
import platform
from typing import Iterable, List, Sequence, Tuple, Union

import onnxruntime

import modules.globals
from modules import platform_info

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
TRU = "TensorrtExecutionProvider"
DML = "DmlExecutionProvider"
ROCM = "ROCMExecutionProvider"
COREML = "CoreMLExecutionProvider"
OPENVINO = "OpenVINOExecutionProvider"

ProviderEntry = Union[str, Tuple[str, dict]]

# CLI/UI aliases.  ``dml`` is kept for backwards compatibility with older
# launch scripts; ``directml`` is the documented spelling.
ALIAS_TO_PROVIDER = {
    "cpu": CPU,
    "cuda": CUDA,
    "tensorrt": TRU,
    "trt": TRU,
    "directml": DML,
    "dml": DML,
    "rocm": ROCM,
    "coreml": COREML,
    "openvino": OPENVINO,
}

_LABELS = {
    CPU: "CPU",
    CUDA: "CUDA (NVIDIA)",
    TRU: "TensorRT (NVIDIA)",
    DML: "DirectML (AMD/Intel)",
    ROCM: "ROCm (AMD)",
    COREML: "CoreML (Apple)",
    OPENVINO: "OpenVINO (Intel)",
}

# Order used to build the --execution-provider choices and UI list.
_CHOICE_ORDER = ["auto", "directml", "cuda", "tensorrt", "rocm", "coreml", "openvino", "cpu"]

# Aliases offered in the UI.  Every option stays selectable: choosing an
# unavailable one produces an explicit error instead of a silent fallback.
UI_BACKEND_CHOICES: List[Tuple[str, str]] = [
    ("auto", "Auto"),
    ("directml", "AMD DirectML"),
    ("cuda", "NVIDIA CUDA"),
    ("tensorrt", "NVIDIA TensorRT"),
    ("cpu", "CPU"),
]


class ProviderSelectionError(RuntimeError):
    """Requested accelerator cannot be honored in the current environment."""


def available_providers() -> List[str]:
    return list(onnxruntime.get_available_providers())


def provider_name(entry: ProviderEntry) -> str:
    return entry[0] if isinstance(entry, tuple) else entry


def provider_names(providers: Iterable[ProviderEntry]) -> List[str]:
    return [provider_name(p) for p in providers]


def is_dml(providers: Iterable[ProviderEntry]) -> bool:
    return DML in provider_names(providers)


def _installed_ort_flavors() -> List[str]:
    flavors = []
    for dist in ("onnxruntime-directml", "onnxruntime-gpu", "onnxruntime",
                 "onnxruntime-openvino", "onnxruntime-silicon"):
        try:
            flavors.append(f"{dist} {importlib.metadata.version(dist)}")
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return flavors


def describe_unavailable(alias: str) -> str:
    """Human-readable reason why ``alias`` cannot be used right now."""
    provider = ALIAS_TO_PROVIDER.get(alias.lower())
    available = available_providers()
    installed = ", ".join(_installed_ort_flavors()) or "unknown"
    base = (
        f"'{alias}' ({provider}) is not available in the installed ONNX Runtime "
        f"build (installed: {installed}; providers: {available})."
    )
    if provider == DML:
        return (
            base
            + " DirectML requires the onnxruntime-directml package, which cannot "
            "be installed alongside onnxruntime-gpu. Run "
            "'pip uninstall -y onnxruntime-gpu onnxruntime' then "
            "'pip install onnxruntime-directml==1.24.4'."
        )
    if provider == CUDA:
        name, vendor = platform_info.primary_gpu()
        if vendor == "amd":
            return (
                base
                + f" The installed GPU is {name} (AMD); CUDA only works on "
                "NVIDIA hardware. Use DirectML instead."
            )
        return base + " CUDA requires onnxruntime-gpu and an NVIDIA GPU."
    if provider == CPU:
        return base
    return base


def auto_alias() -> str:
    """Pick the best alias for this machine (vendor-aware)."""
    available = available_providers()
    _name, vendor = platform_info.primary_gpu()

    if vendor == "nvidia":
        if CUDA in available:
            return "cuda"
        if TRU in available:
            return "tensorrt"
    # AMD/Intel: DirectML is the hardware acceleration path on Windows.
    if vendor in ("amd", "intel") and DML in available:
        return "directml"
    if platform_info.IS_APPLE_SILICON and COREML in available:
        return "coreml"
    # Unknown vendor: an available CUDA build implies an NVIDIA machine.
    if CUDA in available and vendor == "unknown":
        return "cuda"
    if DML in available:
        return "directml"
    if TRU in available:
        return "tensorrt"
    if COREML in available:
        return "coreml"
    if OPENVINO in available:
        return "openvino"
    if ROCM in available:
        return "rocm"
    return "cpu"


def available_aliases() -> List[str]:
    """Aliases accepted by ``--execution-provider`` on this machine."""
    available = available_providers()
    choices = []
    for alias in _CHOICE_ORDER:
        if alias == "auto":
            choices.append(alias)
            continue
        provider = ALIAS_TO_PROVIDER[alias]
        if provider in available:
            choices.append(alias)
    # 'dml' is accepted as a synonym for compatibility with old scripts.
    if "directml" in choices:
        choices.append("dml")
    if "cpu" not in choices:
        choices.append("cpu")
    return choices


def resolve_chain(alias: str) -> List[str]:
    """Resolve a user-facing alias into canonical EP names.

    Raises :class:`ProviderSelectionError` when the requested accelerator is
    not available — never returns CPU for a GPU request.
    """
    key = (alias or "auto").lower()
    if key == "auto":
        key = auto_alias()
    provider = ALIAS_TO_PROVIDER.get(key)
    if provider is None:
        raise ProviderSelectionError(
            f"Unknown execution provider '{alias}'. "
            f"Valid choices: {', '.join(available_aliases())}"
        )
    available = available_providers()
    if provider not in available:
        raise ProviderSelectionError(describe_unavailable(key))
    if provider == TRU:
        chain = [p for p in (TRU, CUDA) if p in available]
        return chain or [CPU]
    return [provider]


def detection_providers() -> List[str]:
    """Execution providers for the face analyser (detection/recognition).

    The swapper always uses ``modules.globals.execution_providers``. This
    lets detection run on a different device so the two stages can be split
    between GPU and CPU (``detection_device``):

    * ``auto`` -> follow the selected backend
    * ``gpu``  -> force a GPU provider (CUDA, else DirectML) even if the
                  backend was set to CPU
    * ``cpu``  -> force CPU detection while the swapper keeps its GPU
    """
    device = (getattr(modules.globals, "detection_device", "auto") or "auto").lower()
    available = available_providers()

    if device == "cpu":
        return [CPU]

    if device == "gpu":
        if CUDA in available:
            return [CUDA]
        if DML in available:
            return [DML]
        gpu_available = [p for p in available if p != CPU]
        return gpu_available[:1] or [CPU]

    # auto: mirror the chosen backend, keeping only providers really present.
    chain = [p for p in modules.globals.execution_providers if p in available]
    return chain or resolve_chain("auto")


def provider_label(providers: Sequence[ProviderEntry]) -> str:
    names = provider_names(providers)
    if not names:
        return "not selected"
    if names == [CPU]:
        return "CPU"
    return " + ".join(_LABELS.get(n, n) for n in names)


def has_gpu_provider(providers: Sequence[ProviderEntry]) -> bool:
    return any(n != CPU for n in provider_names(providers))


def build_session_options(providers: Sequence[ProviderEntry]):
    """SessionOptions tuned for the selected providers.

    DirectML requires sequential execution and is incompatible with the
    memory-pattern optimization; ORT can force those itself, but doing it
    explicitly keeps behaviour stable across ONNX Runtime versions.
    """
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    options.log_severity_level = 2  # warnings/errors only
    if is_dml(providers):
        options.enable_mem_pattern = False
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    return options


def build_provider_config(providers: Sequence[ProviderEntry] | None = None) -> List[ProviderEntry]:
    """Expand provider names with provider-specific options."""
    if providers is None:
        providers = modules.globals.execution_providers
    config: List[ProviderEntry] = []
    for entry in providers:
        name = provider_name(entry)
        if isinstance(entry, tuple):
            config.append(entry)
        elif name == DML:
            device_id = 0
            try:
                device_id = int(modules.globals.dml_device_id)
            except Exception:
                pass
            config.append((DML, {"device_id": device_id}))
        elif name == OPENVINO:
            config.append(platform_info.OPENVINO_PROVIDER_CONFIG)
        elif name == COREML and platform_info.IS_APPLE_SILICON:
            config.append((
                COREML,
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",
                    "SpecializationStrategy": "FastPrediction",
                    "AllowLowPrecisionAccumulationOnGPU": 1,
                    "EnableOnSubgraphs": 1,
                },
            ))
        else:
            config.append(entry)
    return config


def dml_lock():
    """The one lock serializing DirectML inference (RLock: nestable)."""
    return modules.globals.dml_lock


def run_session(session, output_names, input_feed):
    """``session.run`` that serializes DirectML calls.

    DirectML does not support concurrent ``Run`` calls on a session, so all
    DML inference in the process shares one re-entrant lock.
    """
    if DML in session.get_providers():
        with dml_lock():
            return session.run(output_names, input_feed)
    return session.run(output_names, input_feed)


def install_insightface_defaults() -> None:
    """Give insightface-created sessions DML-safe SessionOptions.

    ``insightface.model_zoo.get_model`` drops ``sess_options``, so the
    detection / recognition / landmark sessions would otherwise be built with
    ORT defaults.  This one-time patch forwards our options when none are
    supplied.
    """
    try:
        from insightface.model_zoo import model_zoo as _model_zoo
    except Exception:
        return
    cls = getattr(_model_zoo, "PickableInferenceSession", None)
    if cls is None or getattr(cls, "_dlc_default_options", False):
        return
    original_init = cls.__init__

    def __init__(self, model_path, **kwargs):
        if not kwargs.get("sess_options"):
            providers = kwargs.get("providers") or modules.globals.execution_providers
            kwargs["sess_options"] = build_session_options(providers)
        original_init(self, model_path, **kwargs)

    cls.__init__ = __init__
    cls._dlc_default_options = True


def verify_session(session, requested: Sequence[ProviderEntry], context: str) -> None:
    """Fail loudly when an accelerator request ended up on CPU."""
    requested_names = provider_names(requested)
    gpu_requested = [n for n in requested_names if n != CPU]
    if not gpu_requested:
        return
    active = session.get_providers()
    if not any(name in active for name in gpu_requested):
        raise RuntimeError(
            f"{context}: requested {gpu_requested}, but the ONNX Runtime "
            f"session runs on {active}. GPU acceleration did NOT start."
        )


def print_selection_banner(providers: Sequence[ProviderEntry]) -> None:
    """Print the user-facing GPU / execution-provider report."""
    name, vendor = platform_info.primary_gpu()
    names = provider_names(providers)
    gpu_enabled = has_gpu_provider(providers)
    print(f"GPU: {name}", flush=True)
    print(f"Execution Provider: {provider_label(providers)} ({', '.join(names) or 'none'})", flush=True)
    print(
        f"GPU Acceleration: {'ENABLED' if gpu_enabled else 'DISABLED (CPU inference)'}",
        flush=True,
    )
    if DML in names:
        print(
            "DirectML: memory pattern disabled, sequential execution, serialized Run calls",
            flush=True,
        )
    elif vendor == "amd" and not gpu_enabled:
        print(
            "DirectML unavailable: " + describe_unavailable("directml"),
            flush=True,
        )


def operating_system() -> str:
    return f"{platform.system()} {platform.machine()}"
