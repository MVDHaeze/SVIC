import os
import pathlib as p

# DIR
ROOT_DIR = next(
    parent
    for parent in p.Path(__file__).resolve().parents
    if (parent / "pyproject.toml").exists()
)
KAGGLE_DATA_IN = "dansbecker/food-101"
DATA_RAW_DIR = ROOT_DIR / "data/01_raw"
DATA_IMG_DIR = DATA_RAW_DIR / "food-101/food-101/images"
DATA_INT_DIR = ROOT_DIR / "data/02_int"
DATA_PROC_DIR = ROOT_DIR / "data/03_processed"


# SAMPLING
SEED = 42
IMG_CLASSES = ["hot_dog"]
IMG_EXT = {".jpg", ".jpeg", ".png"}


# CNN
CLASSES = ["hot_dog", "not_hot_dog"]
IMG_INTPUT_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
TRAIN_TEST_SPLIT = 0.3
