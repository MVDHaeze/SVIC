import random
import shutil
from svic.constants import (
    DATA_IMG_DIR,
    DATA_INT_DIR,
    IMG_CLASSES,
    IMG_EXT,
    SEED,
    KAGGLE_DATA_IN,
    DATA_RAW_DIR,
)
import kagglehub

random.seed(SEED)


kagglehub.dataset_download(KAGGLE_DATA_IN, output_dir=DATA_RAW_DIR)


def retrieve_images(folder):
    return [file for file in folder.rglob("*") if file.suffix.lower() in IMG_EXT]


def copy_files(files, out):
    out.mkdir(parents=True, exist_ok=True)
    for file in files:
        shutil.copy2(file, out / f"{file.parent.name}_{file.name}")


img_topredict = {}
for cat in IMG_CLASSES:
    cat_dir = DATA_IMG_DIR / cat
    if not cat_dir.is_dir():
        print(f"WARNING: folder '{cat}' not found in {DATA_IMG_DIR}, skipping.")
        continue
    img_topredict[cat] = retrieve_images(cat_dir)

if not img_topredict:
    raise FileNotFoundError(f"None of {IMG_CLASSES} found in {DATA_IMG_DIR}")

img_all = []
for subdir in DATA_IMG_DIR.iterdir():
    if subdir.is_dir() and subdir.name not in IMG_CLASSES:
        img_all.extend(retrieve_images(subdir))

n = sum(len(files) for files in img_topredict.values())
if len(img_all) < n:
    raise ValueError(
        f"Need {n} other images (one matched sample per kept folder), "
        f"but only {len(img_all)} are available."
    )

random.shuffle(img_all)
img_sampled = {}
start = 0
for cat, files in img_topredict.items():
    img_sampled[cat] = img_all[start : start + len(files)]
    start += len(files)

for cat, files in img_topredict.items():
    copy_files(files, DATA_INT_DIR / cat)
    copy_files(img_sampled[cat], DATA_INT_DIR / f"not_{cat}")
    print(f"{cat}: {len(files)} kept + {len(img_sampled[cat])} sampled")
