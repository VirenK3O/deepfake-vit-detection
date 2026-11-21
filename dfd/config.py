"""Settings shared by every step, so all datasets are handled the same way."""

SEED = 42

# Face extraction (same values as the Phase 3 EDA)
TRAIN_FRAMES = 16       # frames per training / validation video
TEST_FRAMES = 32        # frames per test video (16, 8 and 4 are taken from these for the ablation)
IMG_SIZE = 224          # every face crop is resized to 224x224
MARGIN = 0.2            # extra space around the face box
MIN_CONFIDENCE = 0.9    # MTCNN faces below this score are ignored
DETECT_SIZE = 640       # frames are shrunk to this size only for detection

FF_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
FF_SPLIT_URL = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json"

# Training (Phase 3 plan)
EPOCHS = 10
BATCH_SIZE = 32
LR = 1e-4
WEIGHT_DECAY = 0.05
PATIENCE = 3            # stop if validation AUC has not improved for 3 epochs

# timm model names
MODELS = {
    "xception": "legacy_xception",
    "deit_small": "deit_small_patch16_224",
    "mobilevit_s": "mobilevit_s",
}
