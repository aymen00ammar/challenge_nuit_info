import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Create directories if they don't exist
os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Hyperparameters based on explicit task constraints
WINDOW_SIZE = 20       # sequence length = 20
HORIZON = 1
BATCH_SIZE = 32        # batch size = 32
EPOCHS = 20            # Train for 20 epochs
LEARNING_RATE = 0.001  # learning rate = 0.001

# Model Architecture Constraints
HIDDEN_DIM_1 = 64
HIDDEN_DIM_2 = 32
FC_UNITS = 16
DROPOUT_RATE = 0.2
