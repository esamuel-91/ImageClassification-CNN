from src.imageclassification_cnn.exception import ImageClassificationException
from src.imageclassification_cnn import logger
from box import ConfigBox
from ensure import ensure_annotations
from typing import Any
import joblib
import yaml
import json
import tensorflow as tf
from pathlib import Path
import sys
import os


@ensure_annotations
def read_yaml(path_to_yaml: Path) -> ConfigBox:
    """
    reads the yaml file from the path provided and returns the output as ConfigBox

    Args:
        path_to_yaml (Path): path to the yaml file
    Raises:
        ValueError: if yaml file is empty
    Return:
        ConfigBox: ConfigBox type
    """
    try:
        with open(file=path_to_yaml, mode="r") as yamlfile:
            content = yaml.safe_load(yamlfile)
            logger.info(f"YAML file loaded successfully from: {path_to_yaml}")

            if not content:
                raise ValueError("YAML file is empty...")

        return ConfigBox(content)
    except Exception as e:
        logger.exception("Exception occured while reading the yamlfile.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def create_directories(list_of_directories: list, verbose: bool = True):
    """
    creates the directories mentioned in the list

    Args:
        list_of_directories (list): list of directories to be created
        verbose (bool):
            if true:
                - logs the directory created
    """
    try:
        if len(list_of_directories) == 0:
            raise ValueError("List of directories is empty...")

        for dir in list_of_directories:
            os.makedirs(dir, exist_ok=True)

            if verbose:
                logger.info(f"Directory created: {dir}")
    except Exception as e:
        logger.exception("Exception occured while creating the directories.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def save_json(path_to_json: Path, data: dict):
    """
    saves the data in json format to the path provided

    Args:
        path_to_json (Path): save path for the json file
        data (dict): data to be saved in JSON format
    """
    try:
        with open(file=path_to_json, mode="w") as jsonfile:
            json.dump(data, jsonfile, indent=4)
            logger.info(f"JSON file saved successfully at: {path_to_json}")
    except Exception as e:
        logger.exception("Exception occured while saving the jsonfile.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def load_json(path_to_json: Path) -> ConfigBox:
    """
    loads the json file from the path provided and returns the output as ConfigBox

    Args:
        path_to_json (Path): path to the jsonfile
    Return:
        ConfigBox: ConfigBox type
    """
    try:
        with open(file=path_to_json, mode="r") as jsonfile:
            data = json.load(jsonfile)
            logger.info(f"JSON file loaded successfully from: {path_to_json}")
        return ConfigBox(data)
    except Exception as e:
        logger.exception("Exception occured while loading the jsonfile.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def save_bin(path_to_bin: Path, data: Any):
    """
    saves the data in binary format to the path provided.

    Args:
        path_to_bin (Path): save path for the binary file
        data (Any): data to be saved in binary format
    """
    try:
        joblib.dump(value=data, filename=path_to_bin)
        logger.info(f"Binary file saved successfully at: {path_to_bin}")
    except Exception as e:
        logger.exception("Exception occured while saving the binary file.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def load_bin(path_to_bin: Path):
    """
    loads the binary file from the path provided and returns the file.

    Args:
        path_to_bin (Path): path to the binary file
    Return:
        - binary file
    """
    try:
        bin = joblib.load(filename=path_to_bin)
        logger.info(f"Binary file loaded successfully from: {path_to_bin}")
        return bin
    except Exception as e:
        logger.exception("Exception occured while loading the binary file.")
        raise ImageClassificationException(e, sys) from e


def save_model(filepath: Path, model: tf.keras.Model):
    """
    saves the model in h5 format to the path provided

    Args:
        filepath (Path): save path for the model
        model (tf.keras.Model): model to be saved in h5 format
    """
    try:
        model.save(filepath=filepath)
        logger.info(f"Model successfully saved at: {filepath}")
    except Exception as e:
        logger.exception("Exception occured while saving the model.")
        raise ImageClassificationException(e, sys) from e


@ensure_annotations
def get_size(filepath: Path) -> str:
    """
    Fetches the file from the path provided and returns the size of the file in KB

    Args:
        filepath (Path): path of the file
    Return:
        - size of the file in KB
    """
    try:
        size_in_kb = round(os.path.getsize(filepath) / 1024)
        logger.info(f"~ {size_in_kb} KB")
        return f"~ {size_in_kb} KB"
    except Exception as e:
        logger.exception("Exception occured while getting the size of the file.")
        raise ImageClassificationException(e, sys) from e
