import os 
import logging
from pathlib import Path

os.makedirs('logs',exist_ok=True)
LOG_FILE = os.path.join('logs','project_skeleton.log')
logging.basicConfig(
    filename=LOG_FILE,
    format="[%(asctime)s]: %(message)s",
    level=logging.INFO
)

project_name = 'imageclassification_cnn'

list_of_files = [
    '.github/workflows/.gitkeep',
    f"src/{project_name}/__inti__.py",
    f"src/{project_name}/components/__init__.py",
    f"src/{project_name}/pipeline/__init__.py",
    f"src/{project_name}/utils/__init__.py",
    f"src/{project_name}/utils/common.py",
    f"src/{project_name}/entity/__init__.py",
    f"src/{project_name}/entity/config_entity.py",
    f"src/{project_name}/config/__init__.py",
    f"src/{project_name}/config/configuration.py",
    f"src/{project_name}/constants/__init__.py",
    f"src/{project_name}/exception/__init__.py",
    "config/config.yaml",
    "config/params.yaml",
    "Dockerfile",
    "app.py",
    "requirements.txt",
    "requirements_dev.txt",
    "research/trials.ipynb",
    "tests/__init__.py",
    "tests/unit/__init__.py",
    "tests/integration/__init__.py",
    "templates/form.html",
    "templates/index.html",
    "templates/result.html",
    "tox.ini",
    "dvc.yaml"
]

for filepath in list_of_files:
    filepath = Path(filepath)
    filedir, filename = os.path.split(filepath)

    if filedir != "":
        os.makedirs(filedir,exist_ok=True)
        logging.info(f"Directory created: {filedir}")

    if (not filepath.exists()) or (os.path.getsize(filepath)==0):
        filepath.touch(exist_ok=True)
        logging.info(f"Created an empty file: {filename}")
    else:
        logging.info(f"{filepath} already exists!")