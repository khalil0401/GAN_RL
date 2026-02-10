import torch
import numpy as np
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from dqn import QNetwork
from utils import *

# Load Constants
# Ensure these match training
MODEL_PATH = "saved_models/global_dqn.pth"

def evaluate():
    print("--- Starting Evaluation ---")
    
    # 1. Load Data (Use a different split or same if just verifying)
    # Ideally load_and_preprocess_data should support train/test split. 
    # For now, we load variables.
    benign_pool, attack_pool, feature_dim = load_and_preprocess_data("train_test_network.csv")
    
    if benign_pool is None:
        return

    # Use Validation Set (e.g. last 20% of data if we split properly, here we simulate by sampling)
    # Let's create a test set of 10,000 samples
    test_size = 10000
    test_data = []
    test_labels = []
    
    # Stratified Sampling
    for _ in range(test_size // 2):
        if len(benign_pool) > 0:
            idx = np.random.randint(0, len(benign_pool))
            test_data.append(benign_pool[idx])
            test_labels.append(0)
            
        if len(attack_pool) > 0:
            idx = np.random.randint(0, len(attack_pool))
            test_data.append(attack_pool[idx])
            test_labels.append(1)
            
    test_data = np.array(test_data)
    test_labels = np.array(test_labels)
    
    print(f"Test Set Created: {len(test_data)} samples.")
    
    # 2. Load Model
    model = QNetwork(feature_dim, 3).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        print(f"Model loaded from {MODEL_PATH}")
    except FileNotFoundError:
        print("Model file not found. Run main.py first.")
        return

    # 3. Inference Loop
    predictions = []
    latencies = []
    
    print("Running Inference...")
    with torch.no_grad():
        for i in range(len(test_data)):
            start_time = time.time()
            
            state = torch.FloatTensor(test_data[i]).unsqueeze(0).to(DEVICE)
            q_values = model(state)
            action = q_values.argmax().item()
            
            end_time = time.time()
            latencies.append((end_time - start_time) * 1000)
            
            # Map action to label (0=Normal, 1=Block/Alert -> Attack)
            pred_label = 1 if action > 0 else 0
            predictions.append(pred_label)

    # 4. Metrics
    acc = accuracy_score(test_labels, predictions)
    prec = precision_score(test_labels, predictions, zero_division=0)
    rec = recall_score(test_labels, predictions, zero_division=0)
    f1 = f1_score(test_labels, predictions, zero_division=0)
    avg_latency = np.mean(latencies)
    
    print("\n--- Evaluation Results ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"Avg Latency: {avg_latency:.4f} ms")
    
    # Confusion Matrix
    cm = confusion_matrix(test_labels, predictions)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Optional: Save results
    with open("evaluation_results.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Recall: {rec:.4f}\n")
        f.write(f"F1: {f1:.4f}\n")

if __name__ == "__main__":
    evaluate()
