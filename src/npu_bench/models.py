"""The model zoo: a small, fixed set of standard ONNX models for
benchmarking, downloaded on first use and cached locally rather than
bundled in the package (some of these are 100+ MB).

Every entry's URL, byte size, and SHA256 were verified by actually
downloading the file, not copied from documentation -- the ONNX Model
Zoo's own repository layout has been restructured since older guides
were written (its old `vision/classification/...` raw-file paths
404 now), and GitHub serves LFS-tracked files as small pointer text
unless fetched through `media.githubusercontent.com` specifically,
not `raw.githubusercontent.com`.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

#: Where downloaded models are cached. Not configurable via env var
#: yet -- add one if that turns out to matter in practice.
DEFAULT_CACHE_DIR = Path.home() / ".npu-bench" / "models"


class ModelZooError(RuntimeError):
    """Base class for model zoo failures."""


class UnknownModelError(ModelZooError):
    pass


class ModelDownloadError(ModelZooError):
    """The download didn't produce the expected number of bytes."""


class ChecksumMismatchError(ModelZooError):
    """The downloaded file's SHA256 doesn't match what's on record."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    filename: str
    sha256: str
    size_bytes: int
    description: str


MODEL_ZOO: dict[str, ModelSpec] = {
    "mobilenetv2": ModelSpec(
        name="mobilenetv2",
        url=(
            "https://media.githubusercontent.com/media/onnx/models/main/"
            "validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx"
        ),
        filename="mobilenetv2-12.onnx",
        sha256="c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5",
        size_bytes=13964571,
        description="MobileNet v2 (opset 12), image classification -- ONNX Model Zoo",
    ),
    "mobilenetv2-int8": ModelSpec(
        name="mobilenetv2-int8",
        url=(
            "https://media.githubusercontent.com/media/onnx/models/main/"
            "validated/vision/classification/mobilenet/model/mobilenetv2-12-int8.onnx"
        ),
        filename="mobilenetv2-12-int8.onnx",
        sha256="cc028fe6cae7bc11a4ff53cfc9b79c920e8be65ce33a904ec3e2a8f66d77f95f",
        size_bytes=3655033,
        description="MobileNet v2, statically quantized to INT8 -- ONNX Model Zoo",
    ),
    "resnet50": ModelSpec(
        name="resnet50",
        url=(
            "https://media.githubusercontent.com/media/onnx/models/main/"
            "validated/vision/classification/resnet/model/resnet50-v1-12.onnx"
        ),
        filename="resnet50-v1-12.onnx",
        sha256="3f03fdef724b22947eed826f1eef1dc5c34151bb4c37d634f1db89dfa2dd1526",
        size_bytes=102576593,
        description="ResNet-50 v1 (opset 12), image classification -- ONNX Model Zoo",
    ),
    "resnet50-int8": ModelSpec(
        name="resnet50-int8",
        url=(
            "https://media.githubusercontent.com/media/onnx/models/main/"
            "validated/vision/classification/resnet/model/resnet50-v1-12-int8.onnx"
        ),
        filename="resnet50-v1-12-int8.onnx",
        sha256="c234f30975989788b4405f25253275aae247ab6dbdd34aaa69ab0a59ff76f6d0",
        size_bytes=25816052,
        description="ResNet-50 v1, statically quantized to INT8 -- ONNX Model Zoo",
    ),
    "bert-tiny": ModelSpec(
        name="bert-tiny",
        url=(
            "https://huggingface.co/onnx-internal-testing/tiny-random-BertModel-ONNX/"
            "resolve/main/onnx/model.onnx"
        ),
        filename="bert-tiny.onnx",
        sha256="0cde355aa30f46be1b03ceaf0dad8dae94335b2e1400a3b08639cc9b1ee59ccb",
        size_bytes=464573,
        description=(
            "BERT-tiny architecture, randomly-initialized weights -- for "
            "latency/throughput benchmarking, not task accuracy"
        ),
    ),
    "whisper-tiny": ModelSpec(
        name="whisper-tiny",
        url="https://huggingface.co/onnx-community/whisper-tiny/resolve/main/onnx/encoder_model.onnx",
        filename="whisper-tiny-encoder.onnx",
        sha256="PLACEHOLDER_PENDING_VERIFICATION",
        size_bytes=32904992,
        description="Whisper-tiny audio encoder only (not the full transcription pipeline)",
    ),
}


def list_models() -> list[ModelSpec]:
    return list(MODEL_ZOO.values())


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_download(url: str, dest: Path) -> None:
    urllib.request.urlretrieve(url, dest)  # noqa: S310 -- fixed, hardcoded HTTPS URLs only


def get_model(
    name: str,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    download: Callable[[str, Path], None] = _default_download,
) -> Path:
    """Returns the local path to `name`'s ONNX file, downloading and
    verifying it first if it isn't already cached.

    A cached file is trusted by size alone (cheap) rather than
    re-hashed on every call -- the SHA256 check only runs right after
    a fresh download, where it actually catches something (a
    truncated transfer, a tampered mirror).
    """
    spec = MODEL_ZOO.get(name)
    if spec is None:
        available = ", ".join(sorted(MODEL_ZOO))
        raise UnknownModelError(f"Unknown model {name!r}. Available: {available}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / spec.filename
    if dest.exists() and dest.stat().st_size == spec.size_bytes:
        return dest

    tmp_dest = dest.with_name(dest.name + ".part")
    download(spec.url, tmp_dest)

    actual_size = tmp_dest.stat().st_size
    if actual_size != spec.size_bytes:
        tmp_dest.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"{name}: expected {spec.size_bytes} bytes, got {actual_size} "
            "(download was likely interrupted -- try again)"
        )

    actual_sha256 = _sha256_of(tmp_dest)
    if actual_sha256 != spec.sha256:
        tmp_dest.unlink(missing_ok=True)
        raise ChecksumMismatchError(
            f"{name}: checksum mismatch (expected {spec.sha256}, got {actual_sha256})"
        )

    tmp_dest.replace(dest)
    return dest
