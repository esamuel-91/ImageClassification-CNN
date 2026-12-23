from src.imageclassification_cnn.exception import ImageClassificationException
from src.imageclassification_cnn import logger
from src.imageclassification_cnn.config.configuration import DataIngestionConfig
import requests
import zipfile
import sys

from pathlib import Path
from tqdm import tqdm
from src.imageclassification_cnn.utils.common import get_size


class DataIngestion:
    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config

    @staticmethod
    def _get_file_path(path: Path, URL: str):
        try:
            filename = Path(URL).name
            filepath = path / filename
            return filepath
        except Exception as e:
            logger.error("Error occured while getting the filepath.")
            raise e

    def download_file(self):
        """
        Checks whether the file exists in the artifacts folder.
        If it does not, downloads the file from the source URL and saves it in the artifacts folder.
        """
        try:
            logger.info(f"Getting the filepath...")
            filepath = self._get_file_path(
                path=self.config.local_data_path, URL=self.config.source_URL
            )
            self.config.local_data_path.mkdir(parents=True, exist_ok=True)

            if not filepath.exists():
                response = requests.get(self.config.source_URL)
                response.raise_for_status()

                total = int(response.headers.get("Content-Length", 0))

                with (
                    open(file=filepath, mode="wb") as file,
                    tqdm(
                        desc="Downloading File",
                        total=total,
                        unit="iB",
                        unit_scale=True,
                        unit_divisor=1024,
                    ) as progress_bar,
                ):
                    for chunk in response.iter_content(chunk_size=8192):
                        bytes_written = file.write(chunk)
                        progress_bar.update(bytes_written)

                    logger.info(
                        f"File successfully downloaded and saved at: {filepath}"
                    )
            else:
                logger.info(
                    f"File already exists and the size of the file is: {get_size(filepath)}"
                )

        except Exception as e:
            logger.exception("Exception occured while downloading the source file.")
            raise ImageClassificationException(e, sys) from e

    def unzip_dir(self):
        """
        Checks the extension of the file.
        If .zip, then extracts and saves the file to the unzip directory.
        """
        try:
            filepath = self._get_file_path(
                path=self.config.local_data_path, URL=self.config.source_URL
            )

            if filepath.suffix.lower() == ".zip":
                self.config.unzip_data_path.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(file=filepath, mode="r") as zip_ref:
                    for member in tqdm(zip_ref.infolist(), desc="Extracting files"):
                        zip_ref.extract(member, self.config.unzip_data_path)

                    logger.info(
                        f"Zipfile successfully extracted at: {self.config.unzip_data_path}"
                    )
            else:
                logger.info(f"File is not a zipfile: Skipping Extraction")
        except Exception as e:
            logger.error(f"Exception occured while extracting the zipfile.")
            raise ImageClassificationException(e, sys) from e
