from src.imageclassification_cnn.exception import ImageClassificationException
from src.imageclassification_cnn import logger
from src.imageclassification_cnn.config.configuration import PrepareBaseModelConfig
from src.imageclassification_cnn.utils.common import save_model
import mlflow
import traceback
import sys

import tensorflow as tf


class PrepareBaseModel:
    def __init__(self, config: PrepareBaseModelConfig) -> None:
        self.config = config

    def get_base_model(self):
        """
        Loads the base model from the keras pre-train model library.
        - saves the model into the artifacts folder
        """
        try:
            logger.info(f"Fetching the model from keras applications...")
            self.model = tf.keras.applications.resnet50.ResNet50(
                include_top=self.config.include_top,
                weights=self.config.weights,
                input_shape=self.config.image_size,
            )

            logger.info(f"Saving the model into the artifacts folder...")
            self.config.base_model_path.parent.mkdir(parents=True, exist_ok=True)
            save_model(filepath=self.config.base_model_path, model=self.model)
            return self.model
        except Exception as e:
            logger.exception("Exception occured while saving the base model.")
            raise ImageClassificationException(e, sys) from e

    @staticmethod
    def _prepare_base_model(
        model: tf.keras.Model,
        classes: int,
        freeze_all: bool,
        freeze_till: int,
        learning_rate: float,
    ):
        if freeze_all:
            for layer in model.layers:
                layer.trainable = False
        elif (freeze_till is not None) and (freeze_till > 0):
            for layer in model.layers[:-freeze_till]:
                layer.trainable = False

        flatten_in = tf.keras.layers.Flatten()(model.output)
        dense = tf.keras.layers.Dense(units=classes, activation="sigmoid")(flatten_in)

        full_model = tf.keras.models.Model(inputs=model.inputs, outputs=dense)

        full_model.compile(
            optimizer=tf.keras.optimizers.RMSprop(learning_rate=learning_rate),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[tf.keras.metrics.Accuracy(), tf.keras.metrics.AUC()],
        )

        full_model.summary(print_fn=logger.info)
        return full_model

    def get_full_model(self):
        with mlflow.start_run(nested=True, run_name="Preparing Base Model"):
            try:
                base_model = self.get_base_model()
                self.full_model = self._prepare_base_model(
                    model=base_model,
                    classes=self.config.classes,
                    freeze_till=self.config.freeze_till,
                    freeze_all=self.config.freeze_all,
                    learning_rate=self.config.learning_rate,
                )

                logger.info(f"Saving the full model into the artifacts folder...")
                self.config.updated_model_path.parent.mkdir(parents=True, exist_ok=True)
                save_model(
                    filepath=self.config.updated_model_path, model=self.full_model
                )

                mlflow.log_params(
                    {
                        "classes": self.config.classes,
                        "freeze_till": self.config.freeze_till,
                        "freeze_all": self.config.freeze_all,
                        "learning_rate": self.config.learning_rate,
                    }
                )

                return self.full_model
            except Exception as e:
                mlflow.log_text(
                    traceback.format_exc(), "prepare_base_model_traceback.txt"
                )
                logger.info(f"Exception occured while getting the full model.")
                raise ImageClassificationException(e, sys) from e
