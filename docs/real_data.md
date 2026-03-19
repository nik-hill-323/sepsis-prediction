# Using Real PhysioNet Data

The pipeline is built to be compatible with the PhysioNet/Computing in Cardiology Challenge 2019 dataset. Swapping in real data instead of synthetic data requires only a one-line path change in the preprocessing scripts.

## Download

**Training Set A (20,336 patients):**
```bash
cd data/
mkdir -p raw
curl -o raw/training_setA.zip https://archive.physionet.org/users/shared/challenge-2019/training_setA.zip
unzip -q raw/training_setA.zip -d raw/training_setA
```

**Training Set B (20,000 patients, optional):**
```bash
curl -o raw/training_setB.zip https://archive.physionet.org/users/shared/challenge-2019/training_setB.zip
unzip -q raw/training_setB.zip -d raw/training_setB
```

Verify: `ls data/raw/training_setA/*.psv | wc -l` should return 20336.

Alternatively, the dataset is available on [Kaggle](https://www.kaggle.com/datasets/salikhussaini49/prediction-of-sepsis) if you prefer not to use curl.

## Update the Scripts

In `scripts/preprocess.py` and `scripts/preprocess_temporal.py`, update the data path:

```python
# Change from:
data_path = DATA_DIR / "synthetic_large"

# To:
data_path = DATA_DIR / "raw" / "training_setA"
```

Then re-run the full pipeline:

```bash
python scripts/preprocess.py
python scripts/train_baseline.py
python scripts/preprocess_temporal.py
python scripts/train_lstm.py
```

## Expected Results

With 20x more data and real temporal patterns, the PhysioNet utility score should improve significantly (expected range: 0.30–0.45, up from ~0.09 on synthetic data). LSTM models particularly benefit from the richer temporal structure in real ICU data.

## Memory Considerations

If you run into memory issues with the full 20K patient set, reduce the batch size in `train_lstm.py` (from 32 to 16) or process a subset first.
