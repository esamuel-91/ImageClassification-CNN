from src.imageclassification_cnn.config.configuration import ConfigurationManager
from src.imageclassification_cnn.components.data_ingestion import DataIngestion

class DataIngestionTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self):
        config = ConfigurationManager()
        ingestion_config = config.get_ingestion_config()
        data_ingestion = DataIngestion(
            config=ingestion_config
        )

        data_ingestion.download_file()
        data_ingestion.unzip_dir()