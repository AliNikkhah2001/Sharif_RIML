"""Auditable *plans*, not a ReNO loader or an execution authorization.

All factories below are contracts for future, independently reviewed wrappers;
only inert unittest.mock.Mock objects can receive calls in this module. No model
library is imported, checkpoint deserialized, or network request made here.
The verification is a snapshot, not a defense against concurrent file mutation
or malicious Python code. In particular, local_files_only is not an OS network
sandbox. Independently reviewed manifest provenance is the caller's obligation.
"""
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock

try:
    from . import reno_loader_preflight as preflight
except ImportError:
    import reno_loader_preflight as preflight


# This contract deliberately selects safetensors for the Transformers models;
# it does not imply that the original .bin/.pt checkpoints are safe or equivalent.
EXTRA_REQUIRED = {
    "laion_clip": frozenset({"model.safetensors", "preprocessor_config.json",
                             "tokenizer_config.json", "special_tokens_map.json",
                             "tokenizer.json", "vocab.json", "merges.txt"}),
    "pickscore": frozenset({"model.safetensors"}),
    "bert_tokenizer": frozenset({"tokenizer_config.json", "config.json"}),
}

GAPS = preflight.LOAD_BLOCKERS + (
    "Contract wrappers for HPS BPE before import and ImageReward BLIP tokenizer "
    "injection do not exist; the proposed wrapper arguments are not upstream APIs.",
    "Inspect exact installed package versions, architecture config and resources; "
    "trace actual file consumption and deny network at the OS boundary.",
    "Validate checkpoint deserialization safety and state keys, ImageReward device, "
    "shared processor, scheduler, token IDs, outputs and gradients before integration.",
    "Resolve license rights and compare selected safetensors and upstream behavior; "
    "no real model loading is enabled by this contract exercise.",
)


@dataclass(frozen=True)
class Dependency:
    """Symbolic reference to a previous factory output, not a loaded object."""
    name: str


@dataclass(frozen=True)
class RuntimeParameter:
    """Placeholder for a future explicitly validated runtime setting."""
    name: str


@dataclass(frozen=True)
class FactoryCall:
    """An immutable description of a future wrapper invocation."""
    name: str
    kwargs: tuple[tuple[str, object], ...]


@dataclass(frozen=True)
class ConstructorPlan:
    """Immutable manifest snapshot; validation is repeated before each exercise.

    Do not treat this Python object as a capability or a security boundary. Paths
    may change immediately after validation; use OS-enforced immutable staging
    and verify bytes at actual use before any future real integration.
    """
    checkout: str
    roots: tuple[tuple[str, str], ...]
    revisions: tuple[tuple[str, str], ...]
    hashes: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]
    calls: tuple[FactoryCall, ...]
    gaps: tuple[str, ...] = GAPS
    load_ready: bool = False


def _absolute_no_symlinks(value, *, directory):
    # Do not resolve first: doing so would hide symlinks in root ancestors.
    if not isinstance(value, (str, Path)):
        raise ValueError("local absolute path required")
    try:
        path = Path(value)
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError("local absolute path required")
        current = Path(path.anchor)
        for part in path.parts[1:]:
            current = current / part
            if current.is_symlink():
                raise ValueError("symlink path is not permitted")
        if not (path.is_dir() if directory else path.is_file()):
            raise ValueError("local path unavailable")
        return str(path)
    except (OSError, RuntimeError, TypeError):
        raise ValueError("local path unavailable") from None


def _call(name, **kwargs):
    return FactoryCall(name, tuple(kwargs.items()))


def create_plan(checkout, roots, revisions, hashes):
    """Validate the independently reviewed inventory and select fixed local paths.

    The full preflight inventory is required, including the environment role and
    upstream checkout. All roots and checkout must be absolute, without symlink
    components; every file must match the supplied complete hash manifest. The
    manifest itself is not authenticated by this module. No alternate format,
    remote ID, default resource, or constructor fallback is selected.
    """
    checkout = _absolute_no_symlinks(checkout, directory=True)
    if not isinstance(roots, dict) or set(roots) != preflight.ROLES:
        raise ValueError("all inventory roots are required")
    checked_roots = {role: _absolute_no_symlinks(path, directory=True)
                     for role, path in roots.items()}
    preflight.check_inventory(checkout, checked_roots, revisions, hashes)
    for role, required in EXTRA_REQUIRED.items():
        if not required.issubset(hashes[role]):
            raise ValueError(f"missing constructor-selected files for {role}")

    def root(role):
        return checked_roots[role]

    def file(role, name):
        return _absolute_no_symlinks(Path(root(role)) / name, directory=False)

    calls = (
        _call("sd_turbo", pretrained_model_name_or_path=root("sd_turbo"),
              local_files_only=True, variant="fp16", use_safetensors=True,
              torch_dtype=RuntimeParameter("torch_dtype"), memsave=RuntimeParameter("memsave")),
        _call("laion_processor", pretrained_model_name_or_path=root("laion_clip"),
              local_files_only=True),
        _call("laion_model", pretrained_model_name_or_path=root("laion_clip"),
              local_files_only=True, use_safetensors=True),
        _call("pickscore_model", pretrained_model_name_or_path=root("pickscore"),
              local_files_only=True, use_safetensors=True),
        # These are wrapper contracts, not claims about raw HPS/BLIP signatures.
        _call("hps_tokenizer", bpe_path=file("hps_tokenizer", "bpe_simple_vocab_16e6.txt.gz")),
        _call("hps_openclip", model_name="ViT-H-14",
              pretrained=file("laion_clip", "open_clip_pytorch_model.bin"),
              tokenizer=Dependency("hps_tokenizer"), device=RuntimeParameter("device"),
              dtype=RuntimeParameter("torch_dtype")),
        _call("hps_reward", model=Dependency("hps_openclip"),
              tokenizer=Dependency("hps_tokenizer"),
              checkpoint=file("hps", "HPS_v2.1_compressed.pt")),
        _call("bert_tokenizer", pretrained_model_name_or_path=root("bert_tokenizer"),
              local_files_only=True),
        _call("image_reward", checkpoint=file("image_reward", "ImageReward.pt"),
              med_config=file("image_reward", "med_config.json"),
              tokenizer=Dependency("bert_tokenizer"), device=RuntimeParameter("device")),
        _call("clip_reward", model=Dependency("laion_model"),
              processor=Dependency("laion_processor")),
        _call("pickscore_reward", model=Dependency("pickscore_model"),
              processor=Dependency("laion_processor")),
    )
    return ConstructorPlan(
        checkout, tuple(sorted(checked_roots.items())), tuple(sorted(revisions.items())),
        tuple((role, tuple(sorted(entries.items()))) for role, entries in sorted(hashes.items())),
        calls,
    )


def exercise_contracts(plan, factories):
    """Send symbolic arguments to inert CPU test mocks, never actual factories.

    Reject mock subclasses, wrapping, and side effects, and validate the *entire*
    snapshot and graph before making any calls. References remain symbolic; mock
    return values are deliberately not connected. This tests argument wiring,
    not real API compatibility, invocation, model construction, or isolation.
    """
    if type(plan) is not ConstructorPlan:
        raise ValueError("constructor plan required")
    fresh = create_plan(plan.checkout, dict(plan.roots), dict(plan.revisions),
                        {role: dict(entries) for role, entries in plan.hashes})
    if plan != fresh:
        raise ValueError("constructor plan differs from verified inventory")
    if not isinstance(factories, dict) or set(factories) != {call.name for call in fresh.calls}:
        raise ValueError("exact mock factory set required")
    # unittest.mock gives each instance a dynamically generated direct subclass.
    if any(type(factory).__bases__ != (Mock,) or factory.side_effect is not None
           or factory._mock_wraps is not None for factory in factories.values()):
        raise ValueError("only inert Mock factories are permitted")
    for call in fresh.calls:
        factories[call.name](**dict(call.kwargs))


def load_real_upstream(*args, **kwargs):
    """Unconditionally block all real model loading through this module."""
    raise RuntimeError("Real ReNO loading is disabled: " + " ".join(GAPS))
