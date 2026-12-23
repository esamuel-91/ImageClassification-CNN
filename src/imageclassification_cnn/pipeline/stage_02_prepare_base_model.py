from src.imageclassification_cnn.config.configuration import ConfigurationManager
from src.imageclassification_cnn.components.prepare_base_model import PrepareBaseModel

class PrepareBaseModelTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self):
        config = ConfigurationManager()
        base_model_config = config.get_base_model_config()
        prepare_base_model = PrepareBaseModel(
            config=base_model_config
        )

        prepare_base_model.get_base_model()
        prepare_base_model.get_full_model()