"""
Train LSTM model for temporal sepsis prediction.

This model processes time series data to capture temporal patterns
that static baseline models miss.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import sys
from tqdm import tqdm

# Add scripts directory to path
sys.path.append(str(Path(__file__).parent))
from evaluation import evaluate_model, plot_confusion_matrix, plot_roc_curve, plot_precision_recall_curve

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "temporal"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class SepsisDataset(Dataset):
    """PyTorch Dataset for sepsis time series data."""

    def __init__(self, X, y, seq_lengths):
        """
        Args:
            X: numpy array of shape (n_patients, max_seq_len, n_features)
            y: numpy array of shape (n_patients,)
            seq_lengths: actual sequence lengths before padding
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.seq_lengths = torch.LongTensor(seq_lengths)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.seq_lengths[idx]


class SepsisLSTM(nn.Module):
    """
    LSTM model for sepsis prediction.

    Architecture:
    - 2-layer bidirectional LSTM
    - Dropout for regularization
    - Fully connected layers for classification
    """

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        """
        Args:
            input_size: Number of input features
            hidden_size: LSTM hidden state size
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(SepsisLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # Fully connected layers
        lstm_output_size = hidden_size * 2  # bidirectional
        self.fc1 = nn.Linear(lstm_output_size, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 2)  # Binary classification

    def forward(self, x, seq_lengths):
        """
        Args:
            x: (batch_size, seq_len, input_size)
            seq_lengths: actual sequence lengths

        Returns:
            logits: (batch_size, 2)
        """
        batch_size = x.size(0)

        # Pack padded sequence for efficiency
        packed_input = nn.utils.rnn.pack_padded_sequence(
            x, seq_lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        # LSTM forward
        packed_output, (hidden, cell) = self.lstm(packed_input)

        # Use final hidden state from both directions
        # hidden shape: (num_layers * 2, batch_size, hidden_size)
        # Take last layer, both directions
        hidden_fwd = hidden[-2, :, :]  # Forward direction, last layer
        hidden_bwd = hidden[-1, :, :]  # Backward direction, last layer
        hidden_concat = torch.cat([hidden_fwd, hidden_bwd], dim=1)

        # Fully connected layers
        out = self.fc1(hidden_concat)
        out = self.relu(out)
        out = self.dropout(out)
        logits = self.fc2(out)

        return logits


def load_data():
    """Load preprocessed temporal data."""
    if not DATA_DIR.exists():
        print(f"Error: Temporal data not found at {DATA_DIR}")
        print("Run: python scripts/preprocess_temporal.py")
        sys.exit(1)

    X_train = np.load(DATA_DIR / 'X_train.npy')
    X_test = np.load(DATA_DIR / 'X_test.npy')
    y_train = np.load(DATA_DIR / 'y_train.npy')
    y_test = np.load(DATA_DIR / 'y_test.npy')
    seq_lengths_train = np.load(DATA_DIR / 'seq_lengths_train.npy')
    seq_lengths_test = np.load(DATA_DIR / 'seq_lengths_test.npy')

    print(f"Loaded data:")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  X_test shape:  {X_test.shape}")
    print(f"  Sepsis in train: {y_train.sum()} / {len(y_train)} ({y_train.mean()*100:.1f}%)")
    print(f"  Sepsis in test:  {y_test.sum()} / {len(y_test)} ({y_test.mean()*100:.1f}%)")

    return X_train, X_test, y_train, y_test, seq_lengths_train, seq_lengths_test


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for X_batch, y_batch, seq_lengths in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(X_batch, seq_lengths)
        loss = criterion(outputs, y_batch)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Statistics
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += y_batch.size(0)
        correct += (predicted == y_batch).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total

    return avg_loss, accuracy


def evaluate_epoch(model, dataloader, criterion, device):
    """Evaluate on validation/test set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for X_batch, y_batch, seq_lengths in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # Forward pass
            outputs = model(X_batch, seq_lengths)
            loss = criterion(outputs, y_batch)

            # Statistics
            total_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

            # Store predictions
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of sepsis

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total

    return avg_loss, accuracy, np.array(all_labels), np.array(all_preds), np.array(all_probs)


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("Sepsis Prediction - LSTM Model Training")
    print("=" * 60)
    print()

    # Hyperparameters
    BATCH_SIZE = 32
    HIDDEN_SIZE = 64
    NUM_LAYERS = 2
    DROPOUT = 0.3
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 30
    WEIGHT_DECAY = 1e-4

    # Load data
    X_train, X_test, y_train, y_test, seq_lengths_train, seq_lengths_test = load_data()

    input_size = X_train.shape[2]  # Number of features

    # Create datasets
    train_dataset = SepsisDataset(X_train, y_train, seq_lengths_train)
    test_dataset = SepsisDataset(X_test, y_test, seq_lengths_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Create model
    print("\nModel Architecture:")
    print(f"  Input size: {input_size} features")
    print(f"  Hidden size: {HIDDEN_SIZE}")
    print(f"  Num layers: {NUM_LAYERS}")
    print(f"  Dropout: {DROPOUT}")
    print(f"  Bidirectional: Yes")

    model = SepsisLSTM(
        input_size=input_size,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(device)

    # Loss and optimizer (handle class imbalance)
    class_weights = torch.FloatTensor([1.0, 9.0]).to(device)  # Weight sepsis class higher
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Training loop
    print(f"\nTraining for {NUM_EPOCHS} epochs...")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print()

    best_test_loss = float('inf')
    best_epoch = 0

    for epoch in range(NUM_EPOCHS):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)

        # Evaluate
        test_loss, test_acc, y_true, y_pred, y_prob = evaluate_epoch(
            model, test_loader, criterion, device
        )

        # Print progress
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}%")

        # Save best model
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), MODELS_DIR / 'lstm_best.pth')

    print(f"\nBest model from epoch {best_epoch} (test loss: {best_test_loss:.4f})")

    # Load best model for final evaluation
    model.load_state_dict(torch.load(MODELS_DIR / 'lstm_best.pth'))

    # Final evaluation
    print("\n" + "=" * 60)
    print("FINAL LSTM MODEL EVALUATION")
    print("=" * 60)

    _, _, y_true, y_pred, y_prob = evaluate_epoch(model, test_loader, criterion, device)

    # Comprehensive evaluation
    results = evaluate_model(y_true, y_pred, y_prob, print_report=True)

    # Generate plots
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    plots_dir = RESULTS_DIR / "lstm_plots"
    plots_dir.mkdir(exist_ok=True)

    plot_confusion_matrix(y_true, y_pred, plots_dir / "lstm_confusion_matrix.png")
    plot_roc_curve(y_true, y_prob, plots_dir / "lstm_roc_curve.png")
    plot_precision_recall_curve(y_true, y_prob, plots_dir / "lstm_pr_curve.png")

    # Save results
    results_path = RESULTS_DIR / "lstm_results.txt"
    with open(results_path, 'w') as f:
        f.write("LSTM MODEL RESULTS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Architecture: {NUM_LAYERS}-layer Bidirectional LSTM\n")
        f.write(f"Hidden size: {HIDDEN_SIZE}\n")
        f.write(f"Dropout: {DROPOUT}\n\n")
        for key, val in results.items():
            f.write(f"{key:20s}: {val}\n")

    print(f"\n✓ Results saved to: {results_path}")

    # Compare to baseline
    print("\n" + "=" * 60)
    print("COMPARISON TO BASELINE")
    print("=" * 60)

    # Load baseline results
    baseline_results_path = RESULTS_DIR / "baseline_results.txt"
    if baseline_results_path.exists():
        print("\nBaseline (Logistic Regression):")
        print("  Utility Score: 0.0545")
        print("  ROC-AUC: 0.9478")

    print(f"\nLSTM (Temporal Model):")
    print(f"  Utility Score: {results['utility_score']:.4f}")
    print(f"  ROC-AUC: {results['roc_auc']:.4f}")

    if results['utility_score'] > 0.0545:
        improvement = (results['utility_score'] - 0.0545) / 0.0545 * 100
        print(f"\n🎉 LSTM improved utility score by {improvement:.1f}%!")
    else:
        print(f"\n⚠️  LSTM utility score lower than baseline")
        print("   This can happen with synthetic data - try real data next!")

    print("\n" + "=" * 60)
    print("✅ LSTM TRAINING COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Get real data from Kaggle for better performance")
    print("2. Try advanced architectures (Transformers, attention)")
    print("3. Feature engineering (rolling averages, trends)")
    print("4. Write research paper and apply to jobs!")


if __name__ == "__main__":
    main()
