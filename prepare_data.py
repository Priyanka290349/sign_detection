"""
Picks N random images per letter from the Kaggle ASL zip and copies them
into images/<Letter>/ so sign_detector.py can use them.

Usage:
    python prepare_data.py path/to/downloaded.zip
or  python prepare_data.py path/to/unzipped_folder
"""
import os
import sys
import random
import shutil
import zipfile

LETTERS = "A B C E F G H I K L O U V W Y".split()   # must match WORDS in sign_detector.py
N = 50                                              # images per letter
DST = "images"
EXTS = (".jpg", ".jpeg", ".png")

if len(sys.argv) != 2:
    sys.exit("Usage: python prepare_data.py <zip file or unzipped folder>")

src = sys.argv[1]

# unzip if needed
if src.lower().endswith(".zip"):
    out = "asl_extracted"
    print("Unzipping (this can take a while)...")
    with zipfile.ZipFile(src) as z:
        z.extractall(out)
    src = out

# find folders named A, B, C... anywhere inside src
letter_dirs = {}
for root, dirs, _ in os.walk(src):
    for d in dirs:
        if d in LETTERS and d not in letter_dirs:
            letter_dirs[d] = os.path.join(root, d)

for letter in LETTERS:
    if letter not in letter_dirs:
        print(f"{letter}: folder not found, skipping")
        continue
    files = [f for f in os.listdir(letter_dirs[letter]) if f.lower().endswith(EXTS)]
    pick = random.sample(files, min(N, len(files)))
    os.makedirs(os.path.join(DST, letter), exist_ok=True)
    for f in pick:
        shutil.copy(os.path.join(letter_dirs[letter], f), os.path.join(DST, letter, f))
    print(f"{letter}: copied {len(pick)} images")

print("Done. Now run: python sign_detector.py images")
