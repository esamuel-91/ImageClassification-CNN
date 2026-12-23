from src.imageclassification_cnn.entity.config_entity import *
from src.imageclassification_cnn.constants import *
from pathlib import Path

from src.imageclassification_cnn.utils.common import read_yaml, create_directories


class ConfigurationManager:
    def __init__(
        self, config_file_path=CONFIG_FILE_PATH, params_file_path=PARAMS_FILE_PATH
    ) -> None:
        self.config = read_yaml(config_file_path)
        self.params = read_yaml(params_file_path)

        create_directories([self.config.artifacts_root])

    def get_ingestion_config(self) -> DataIngestionConfig:
        config = self.config.data_ingestion

        create_directories([config.root_dir])

        ingestion_config = DataIngestionConfig(
            root_dir=Path(config.root_dir),
            source_URL=config.source_URL,
            local_data_path=Path(config.local_data_path),
            unzip_data_path=Path(config.unzip_data_path),
        )

        return ingestion_config

    def get_base_model_config(self) -> PrepareBaseModelConfig:
        config = self.config.prepare_base_model
        params = self.params

        create_directories([config.root_dir])

        base_model_config = PrepareBaseModelConfig(
            root_dir=Path(config.root_dir),
            base_model_path=Path(config.base_model_path),
            updated_model_path=Path(config.updated_model_path),
            image_size=params.image_size,
            weights=params.weights,
            include_top=params.include_top,
            learning_rate=params.learning_rate,
            freeze_all=params.freeze_all,
            freeze_till=params.freeze_till,
            classes=params.classes,
        )

        return base_model_config

    def get_trainer_config(self) -> TrainerConfig:
        config = self.config.trainer
        params = self.params

        create_directories([config.root_dir])

        trainer_config = TrainerConfig(
            root_dir=Path(config.root_dir),
            model_path=Path(config.model_path),
            updated_model_path=Path(config.updated_model_path),
            train_path=Path(config.train_path),
            epochs=params.epochs,
            batch_size=params.batch_size,
            image_size=params.image_size,
            learning_rate=params.learning_rate,
        )

        return trainer_config

    def get_evaluation_config(self) -> EvaluationConfig:
        config = self.config.evaluation
        params = self.params

        create_directories([config.root_dir])

        evaluation_config = EvaluationConfig(
            root_dir=Path(config.root_dir),
            model_path=Path(config.model_path),
            train_path=Path(config.train_path),
            score_path=Path(config.score_path),
        )
        return evaluation_config
