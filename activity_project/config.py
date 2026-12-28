# Keep the split and input dimensions consistent.
SEED = 42
TIMESTEPS = 128
CHANNELS = 9
NUM_CLASSES = 6
VAL_FRACTION = 0.2

# Use the same training settings for all models.
UNITS = 64
BATCH_SIZE = 64
EPOCHS = 15
LR = 0.001

# Match the order of the original labels.
CLASS_NAMES = [
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING"
]
