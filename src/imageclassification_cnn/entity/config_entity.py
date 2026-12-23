from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    source_URL: str
    local_data_path: Path
    unzip_data_path: Path

@dataclass(frozen=True)
class PrepareBaseModelConfig:
    root_dir: Path
    base_model_path: Path
    updated_model_path: Path
    image_size: list
    weights: str
    include_top: bool
    learning_rate: float
    freeze_all: bool
    freeze_till: int
    classes: int

@dataclass(frozen=True)
class TrainerConfig:
    root_dir: Path
    model_path: Path
    updated_model_path: Path
    train_path: Path
    epochs: int
    batch_size: int
    image_size: list
    learning_rate: float

@dataclass(frozen=True)
class EvaluationConfig:
    root_dir: Path
    model_path: Path
    train_path: Path
    score_path: Path