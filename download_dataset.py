"""Download and extract the three official GTSRB archives."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / 'dataset'
BASE = 'https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/'
FILES = ['GTSRB_Final_Training_Images.zip', 'GTSRB_Final_Test_Images.zip', 'GTSRB_Final_Test_GT.zip']

def main():
    DATA.mkdir(exist_ok=True)
    for name in FILES:
        archive = DATA / name
        if not archive.exists():
            print(f'Downloading {name}...', flush=True)
            partial = archive.with_suffix('.part')
            urlretrieve(BASE + name, partial)
            partial.replace(archive)
        print(f'Extracting {name}...', flush=True)
        with ZipFile(archive) as z:
            z.extractall(DATA)
    print('Dataset ready. Run python train.py')

if __name__ == '__main__':
    main()
