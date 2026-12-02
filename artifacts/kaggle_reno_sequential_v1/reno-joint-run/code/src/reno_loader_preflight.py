"""Fail-closed inventory preflight for a future pinned ReNO loader.

This module does not import upstream models, deserialize checkpoints, access the
network, or authorize execution. A complete directory inventory is necessary,
not proof that upstream or its dependencies consume only those files. In
particular the upstream constructors use floating remote IDs and cannot yet be
safely bound to these inventories. ``load_real_upstream`` always raises.

Audit: ExplainableML/ReNO bd6f6acfe369ee9c90e2c97c536113bdc1b6dcdb,
``models/utils.py``, ``models/RewardStableDiffusion.py``, ``rewards/{utils,
hps,imagereward,clip,pickscore,base_reward}.py`` and ``training/trainer.py``;
released hpsv2 1.2.0 and image-reward 1.5 source distributions. These are
source observations, not an environment lock or checkpoint provenance proof.

Audit highlights:
* SD-Turbo uses RewardStableDiffusion.from_pretrained(..., variant="fp16",
  torch_dtype=dtype, memsave=memsave). Its pinned model_index selects
  EulerDiscreteScheduler; scheduler_config selects trailing timestep spacing.
  No scheduler override is made for SD-Turbo. The trainer calls apply with
  default guidance 1.0; the existing adapter explicitly uses 0.0. Both disable
  CFG when no time-conditioning projection is present, but equivalence is not
  established for the actual loaded model/configuration.
* All rewards receive one shared Resize(224, bicubic), CenterCrop(224), CLIP
  mean/std Normalize transform. The source constructs HPSLoss(weight, dtype,
  device, cache_dir, memsave), ImageRewardLoss with that same signature, then
  CLIPLoss and PickScoreLoss with an additional shared LAION AutoProcessor.
* HPS creates OpenCLIP ViT-H-14 with LAION pretrained weights before loading
  HPS_v2.1_compressed.pt, and its package tokenizer needs a BPE file absent from
  the audited 1.2.0 source distribution. ImageReward loads ImageReward.pt and
  med_config.json, and BLIP resolves bert-base-uncased separately. The 1.5
  loader uses strict=False for its state dict and retains a device attribute;
  upstream calls RM.load without device and later moves the module. These
  details demand explicit verification, not assumptions about .to().
* Upstream environment.yml pins only part of the environment, omits memsave,
  and several constructors resolve floating hub revisions. HPS and ImageReward
  checkpoints use torch.load; untrusted pickle is unsafe. The experiment uses
  weights HPS=5, ImageReward=1, CLIP=1, PickScore=.05, not CLI CLIP=.01.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import re

try:
    from .reno_pilot import verify_upstream_checkout
    from .reno_teacher import SD_TURBO_REVISION
except ImportError:
    from reno_pilot import verify_upstream_checkout
    from reno_teacher import SD_TURBO_REVISION

# Separate source roles prevent a single file/hash from standing in for all
# models. Revisions are operator-supplied immutable commit IDs, not obtained
# from a mutable local cache or automatically generated from current files.
HUB_ROLES = {
    "sd_turbo": "stabilityai/sd-turbo",
    "laion_clip": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    "hps": "xswu/HPSv2",
    "image_reward": "THUDM/ImageReward",
    "pickscore": "yuvalkirstain/PickScore_v1",
    "bert_tokenizer": "google-bert/bert-base-uncased",
}
ROLES = frozenset((*HUB_ROLES, "hps_tokenizer", "environment"))
# Minimum source-audited fixed names. The inventory also must cover every file
# in each isolated directory. This list is deliberately not called exhaustive:
# loader-dependent weight shards and library resources are not yet resolved.
REQUIRED = {
    # Model index and fp16 variant files at the specified SD-Turbo revision.
    "sd_turbo": frozenset({
        "model_index.json", "scheduler/scheduler_config.json",
        "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
        "tokenizer/merges.txt", "tokenizer/vocab.json",
        "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
        "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
    }),
    "laion_clip": frozenset({"config.json", "open_clip_pytorch_model.bin"}),
    "hps": frozenset({"HPS_v2.1_compressed.pt"}),
    "image_reward": frozenset({"ImageReward.pt", "med_config.json"}),
    "pickscore": frozenset({"config.json"}),
    "bert_tokenizer": frozenset({"vocab.txt"}),
    "hps_tokenizer": frozenset({"bpe_simple_vocab_16e6.txt.gz"}),
    "environment": frozenset({"environment.lock"}),
}
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")

# Audit items requiring an implementation and review, not mere operator claims.
LOAD_BLOCKERS = (
    "Route every SD-Turbo, LAION, HPS, ImageReward, PickScore and BERT "
    "resolution to verified local files, including HPS initial OpenCLIP weights "
    "and both tokenizer resources; prohibit fallback and network access.",
    "Prove complete actual file consumption and bind loaded bytes to the "
    "inventory, including scheduler class/config and dependency package code; "
    "prevent substitutions between verification and loading.",
    "Resolve and independently lock the complete compatible environment, "
    "including memsave_torch, and validate ImageReward device handling and "
    "checkpoint compatibility without unsafe untrusted pickle execution.",
    "Validate real model output and gradients against pinned upstream in an "
    "approved, separately budgeted GPU pilot; this preflight is not approval.",
)


@dataclass(frozen=True)
class InventoryReport:
    """Counts only: do not expose operator paths or inventory contents."""
    files_checked: int
    roles_checked: int
    load_ready: bool = False
    blockers: tuple[str, ...] = LOAD_BLOCKERS


def _valid_relative(value):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and all(p not in ("", ".", "..") for p in value.split("/"))


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_inventory(checkout, roots, revisions, hashes):
    """Check a caller-supplied, independently reviewed local inventory.

    ``roots`` maps each role to an isolated directory, ``revisions`` maps each
    hub role to a full lowercase commit ID, and ``hashes`` maps every role to
    {relative POSIX file path: lowercase SHA-256}. Check every regular file,
    including all configs, tokenizer data and weight shards; symlinks and
    special files are rejected. Directory contents must stay immutable after
    this check, but that guarantee is not enforced here. Expected digests and
    revisions must be independently sourced and reviewed by the operator;
    this function cannot establish their origin or match hub revisions to bytes.
    Errors intentionally omit caller-supplied paths, values, and secrets.
    """
    try:
        verify_upstream_checkout(checkout)
    except Exception:
        raise ValueError("upstream checkout verification failed") from None
    if not isinstance(roots, Mapping) or set(roots) != ROLES:
        raise ValueError("all inventory roots are required")
    if not isinstance(hashes, Mapping) or set(hashes) != ROLES:
        raise ValueError("all inventory hash roles are required")
    if not isinstance(revisions, Mapping) or set(revisions) != set(HUB_ROLES):
        raise ValueError("all hub revisions are required")
    if any(not isinstance(v, str) or not COMMIT.fullmatch(v) for v in revisions.values()):
        raise ValueError("hub revisions must be full lowercase commit IDs")
    if revisions["sd_turbo"] != SD_TURBO_REVISION:
        raise ValueError("SD-Turbo revision differs from the planned revision")

    try:
        directories = {name: Path(root).resolve(strict=True) for name, root in roots.items()}
    except (OSError, TypeError, ValueError, RuntimeError):
        raise ValueError("inventory root unavailable") from None
    dirs = list(directories.values())
    if any(not p.is_dir() for p in dirs) or any(
        a == b or a in b.parents or b in a.parents
        for i, a in enumerate(dirs) for b in dirs[i + 1:]
    ):
        raise ValueError("inventory roots must be disjoint directories")

    count = 0
    for role in sorted(ROLES):
        expected = hashes[role]
        if not isinstance(expected, Mapping) or not expected:
            raise ValueError(f"missing hashes for {role}")
        if any(not _valid_relative(k) or not isinstance(v, str) or not SHA256.fullmatch(v)
               for k, v in expected.items()):
            raise ValueError(f"invalid inventory entry for {role}")
        if not REQUIRED[role].issubset(expected):
            raise ValueError(f"missing source-audited files for {role}")
        root = directories[role]
        try:
            actual = set()
            for path in root.rglob("*"):
                if path.is_symlink():
                    raise ValueError("symlinks are not permitted")
                if path.is_file():
                    actual.add(path.relative_to(root).as_posix())
                elif not path.is_dir():
                    raise ValueError("special files are not permitted")
            if actual != set(expected):
                raise ValueError(f"incomplete inventory for {role}")
            for name, digest in expected.items():
                if _digest(root / name) != digest:
                    raise ValueError(f"hash mismatch for {role}")
            count += len(actual)
        except OSError:
            raise ValueError(f"inventory read failed for {role}") from None
    return InventoryReport(count, len(ROLES))


def load_real_upstream(*args, **kwargs):
    """Never load unverified models; preflight does not remove these blockers."""
    raise RuntimeError("Real ReNO loading is disabled: " + " ".join(LOAD_BLOCKERS))
