"""Load GTSRB and produce balanced clean/occluded batches."""
import csv
from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset'
OUT = ROOT / 'outputs'
SEED = 42

def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return cv2.cvtColor(cv2.resize(image, (32, 32)), cv2.COLOR_BGR2RGB)

def load_originals():
    # Official training images have numeric class directories.
    folders = sorted({p.parent for p in DATA.rglob('*.ppm')
                      if p.parent.name.isdigit() and (p.parent / f'GT-{p.parent.name}.csv').exists()})
    if len(folders) != 43:
        raise FileNotFoundError('Extract the official training archive into dataset/ (43 class folders expected).')
    paths = [(p, int(folder.name)) for folder in folders for p in sorted(folder.glob('*.ppm'))]
    images = np.stack([read_image(p) for p, _ in paths])
    labels = np.array([y for _, y in paths], dtype=np.int32)
    return train_test_split(images, labels, test_size=0.2, random_state=SEED, stratify=labels)

def load_test():
    csv_files = list(DATA.rglob('GT-final_test.csv'))
    if not csv_files:
        raise FileNotFoundError('Extract the official test ground-truth archive into dataset/.')
    lookup = {p.name: p for p in DATA.rglob('*.ppm') if p.stem.isdigit() and not (p.parent / f'GT-{p.parent.name}.csv').exists()}
    with csv_files[0].open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file, delimiter=';'))
    images = np.stack([read_image(lookup[row['Filename']]) for row in rows])
    labels = np.array([int(row['ClassId']) for row in rows], dtype=np.int32)
    return images, labels

def occlude(image, rng, kind=None):
    result = image.copy()
    kind = int(rng.integers(3)) if kind is None else kind
    x, y = map(int, rng.integers(10, 22, size=2))
    if kind == 0:  # Overlapping green leaves
        for dx, dy in [(-4, -2), (4, 2)]:
            cv2.ellipse(result, (x+dx, y+dy), (7, 4), int(rng.integers(180)), 0, 360, (42, 105, 38), -1)
    elif kind == 1:  # Irregular mud patch
        angles = np.linspace(0, 2*np.pi, 10, endpoint=False)
        radii = rng.uniform(6, 10, size=10)
        points = np.column_stack((x + radii*np.cos(angles), y + radii*np.sin(angles))).astype(np.int32)
        cv2.fillPoly(result, [points], (112, 77, 42))
    else:  # Graffiti-like strokes
        color = [(32, 32, 32), (210, 45, 135), (235, 235, 235)][int(rng.integers(3))]
        points = np.array([[x-8,y-5],[x+7,y-3],[x-6,y+4],[x+8,y+6]], np.int32)
        cv2.polylines(result, [points], False, color, 4)
    return result

def augment(images, labels, seed):
    rng = np.random.default_rng(seed)
    # Keep uint8 until the CNN's rescaling layer to reduce memory usage.
    combined = np.empty((2*len(images), 32, 32, 3), dtype=np.uint8)
    combined[:len(images)] = images
    for i, image in enumerate(images):
        combined[len(images)+i] = occlude(image, rng)
    return combined, {'sign': np.tile(labels, 2), 'occlusion': np.repeat([0., 1.], len(images)).astype(np.float32).reshape(-1, 1)}

def save_examples(images):
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(3, 2, figsize=(5, 7))
    for i, kind in enumerate(['Leaves', 'Mud', 'Graffiti']):
        axes[i,0].imshow(images[i]); axes[i,0].set_title('Original')
        axes[i,1].imshow(occlude(images[i], rng, i)); axes[i,1].set_title(kind)
        for ax in axes[i]: ax.axis('off')
    fig.tight_layout(); fig.savefig(OUT / 'occlusion_examples.png'); plt.close(fig)
