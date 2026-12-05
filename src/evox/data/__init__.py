"""Data foundation for EVOX-AI."""

from evox.data.adapters import (
    AGNewsAdapter,
    BaseDatasetAdapter,
    BenchmarkLoadResult,
    CIFAR10Adapter,
    DatasetAdapterError,
    SpeechCommandsAdapter,
    UCF101Adapter,
    load_benchmark_samples,
    register_default_datasets,
)
from evox.data.manifest import (
    DatasetManifest,
    ManifestError,
    SampleManifest,
    compute_file_sha256,
)
from evox.data.pipeline import (
    DeterministicTokenizer,
    MultimodalCollator,
    MultimodalDataset,
    PipelineConfig,
    PipelineError,
    PipelineSample,
    UnifiedDataPipeline,
    multimodal_collate,
)
from evox.data.registry import DatasetEntry, DatasetRegistry, DatasetRegistryError
from evox.data.schemas import VALID_MODALITIES, MultimodalSample, SchemaError
from evox.data.splits import DatasetSplits, SplitError, split_samples
from evox.data.validation import DataValidationError, validate_manifest

__all__ = [
    "AGNewsAdapter",
    "BaseDatasetAdapter",
    "BenchmarkLoadResult",
    "CIFAR10Adapter",
    "DataValidationError",
    "DatasetAdapterError",
    "DatasetEntry",
    "DatasetManifest",
    "DatasetRegistry",
    "DatasetRegistryError",
    "DatasetSplits",
    "ManifestError",
    "DeterministicTokenizer",
    "MultimodalCollator",
    "MultimodalDataset",
    "MultimodalSample",
    "PipelineConfig",
    "PipelineError",
    "PipelineSample",
    "SampleManifest",
    "SchemaError",
    "SpeechCommandsAdapter",
    "SplitError",
    "UCF101Adapter",
    "VALID_MODALITIES",
    "compute_file_sha256",
    "load_benchmark_samples",
    "register_default_datasets",
    "UnifiedDataPipeline",
    "multimodal_collate",
    "split_samples",
    "validate_manifest",
]
