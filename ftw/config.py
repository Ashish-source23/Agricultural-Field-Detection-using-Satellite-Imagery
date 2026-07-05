# =========================================================
# DATA
# =========================================================

DATA_DIR = "../../class3_512_processed_data"

SPLIT_JSON = "spatial512_splits.json"

# =========================================================
# TRAINING
# =========================================================

BATCH_SIZE = 4
LR = 1e-4
EPOCHS = 50
IMG_SIZE = 512
NUM_CLASSES = 3
IN_CHANNELS = 8

DEVICE = "cuda"

IGNORE_INDEX = 255

# =========================================================
# EARLY STOPPING
# =========================================================

EARLY_STOPPING_PATIENCE = 5

MIN_DELTA = 0.0005

# =========================================================
# DATALOADER
# =========================================================

NUM_WORKERS = 6

PIN_MEMORY = True

# =========================================================
# MODEL
# =========================================================

ARCHITECTURE = "unet"
ENCODER_NAME = "timm-efficientnet-b3"
ENCODER_WEIGHTS = "imagenet"
DEEP_SUPERVISION = False

# =========================================================
# CHECKPOINTS
# =========================================================

CHECKPOINT_PATH = "checkpoint_unet_effb3_256.pth"

BEST_MODEL_PATH = "best_unet_effb3_256.pth"

METRICS_PATH = "metrics_unet_effb3_256.json"