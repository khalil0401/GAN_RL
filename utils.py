import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

# Table 3: Simulation Parameters
GAN_TRAINING_EPOCHS = 500
DQN_TRAINING_EPISODES = 1000
GAN_LEARNING_RATE = 0.0001
DQN_LEARNING_RATE = 0.00025
REPLAY_BUFFER_SIZE = 10000
DISCOUNT_FACTOR_GAMMA = 0.99
EXPLORATION_RATE_INITIAL = 1.0
EXPLORATION_RATE_DECAY = 0.995
EXPLORATION_RATE_MIN = 0.01
DATA_PACKET_SIZE_MB = 1
LATENCY_THRESHOLD_MS = 200
GAN_BATCH_SIZE = 64
DQN_BATCH_SIZE = 32
NETWORK_BANDWIDTH_MBPS = 100
ATTACK_FREQUENCY_PER_MIN = (5, 10) # Range 5-10
BATTERY_CAPACITY_EDGE_MAH = 3000

# Simulation Loop Constants
NUM_ROUNDS = 500 
STEPS_PER_ROUND = 20

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Feature dimensions (Updated dynamically after loading data)
INPUT_DIM = 100 # Dimension of noise for Generator
FEATURE_DIM = 128 # Default, will be updated by data loader

# Reward weights (Eq 15)
ALPHA = 1.0 
BETA = 0.1  

def load_and_preprocess_data(filepath):
    """
    Loads network traffic data from CSV, preprocesses it for the customized GAN-DQN model.
    Steps:
    1. Load CSV.
    2. Drop unrelated columns (IPs, Ports, Timestamps if any).
    3. Encode categorical features.
    4. Normalize numerical features.
    5. Split into Benign (for background) and Attack (for zero-day simulation) pools.
    """
    print(f"Loading data from {filepath}...")
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File {filepath} not found.")
        return None, None, 0

    # 1. Cleaning & Feature Selection
    # Dropping identifiers that don't contribute to attack patterns generally
    drop_columns = ['src_ip', 'src_port', 'dst_ip', 'dst_port', 'timestamp'] 
    # Check if they exist before dropping to be safe
    existing_drop = [c for c in drop_columns if c in df.columns]
    df = df.drop(columns=existing_drop)
    
    # 2. Label Processing
    # Assuming 'label' column exists. 0 = Benign, 1 = Attack.
    # If the dataset differs, we might need adjustments.
    if 'label' not in df.columns:
        # Fallback logic or error if crucial label interacts are missing
        print("Warning: 'label' column not found. Assuming 'class' or similar.")
        # Try to find a target column
        potential_targets = [c for c in df.columns if 'label' in c.lower() or 'class' in c.lower() or 'type' in c.lower()]
        if potential_targets:
            target_col = potential_targets[0]
            df.rename(columns={target_col: 'label'}, inplace=True)
        else:
            raise ValueError("No label column found in dataset.")

    # Convert label to int if not already
    # Most IoT datasets: 0/1 or String names
    if df['label'].dtype == 'object':
        le_target = LabelEncoder()
        df['label'] = le_target.fit_transform(df['label']) # Ensure 0/1 mapping is correct later if needed
    
    y = df['label'].values
    X = df.drop(columns=['label', 'type']) # Drop detailed attack type if present, keep binary label for detection

    # 3. Categorical Encoding (Features)
    # Identify object columns
    cat_columns = X.select_dtypes(include=['object']).columns
    for col in cat_columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    # 4. Normalization
    # MinMax scaling to [0, 1] is usually good for Neural Networks
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Update global feature dim
    global FEATURE_DIM
    FEATURE_DIM = X_scaled.shape[1]
    print(f"Data Loaded. New Feature Dimension: {FEATURE_DIM}")

    # 5. Split Pools & Balance (Undersampling Majority)
    benign_indices = np.where(y == 0)[0]
    attack_indices = np.where(y == 1)[0]
    
    # Balancing: Take min count of both
    min_count = min(len(benign_indices), len(attack_indices))
    
    # Shuffle and select top min_count
    np.random.shuffle(benign_indices)
    np.random.shuffle(attack_indices)
    
    benign_pool = X_scaled[benign_indices[:min_count]]
    attack_pool = X_scaled[attack_indices[:min_count]]
    
    print(f"Balanced Data: {len(benign_pool)} Benign, {len(attack_pool)} Attack samples.")
    
    return benign_pool, attack_pool, FEATURE_DIM
