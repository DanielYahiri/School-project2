from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
ZIP_PATH = DATA / "feve.zip"
DATA_DIR = DATA / "feve"
SPLIT_CSV = DATA / "splits" / "split.csv"
EXCLUSIONS_CSV = DATA / "exclusions.csv"
GROUPS_CSV = DATA / "groups.csv"
ANNOT_CSV = DATA / "annotations_paires.csv"
FEAT_DIR = DATA / "features"

MODELS = ROOT / "models"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"

CLASSES = ["category 1", "category 2", "category 3"]
IMG_SIZE = 60          # taille native ; 224 pour ResNet50 / EfficientNet
SEED = 42
SEEDS = [42, 7, 123, 2024, 31]   # répétitions (moyenne ± écart-type)
TEST_SIZE = 0.2
MSE_GROUP = 200   # seuil MSE pixel : en dessous, deux images = même fève
