# Attention Transformer Maze Pathfinding

COL774 Assignment 4 — Learning to solve 6×6 mazes using sequence-to-sequence models. This project implements and compares two pathfinding architectures:

1. **RNN Encoder–Decoder with Bahdanau Attention** — recurrent model with teacher forcing during training
2. **Transformer Encoder–Decoder** — multi-head self-attention with sinusoidal positional encodings

Given a maze adjacency list, origin, and target, each model predicts the optimal coordinate path between start and end.

## Project Structure

```
├── eval.py                 # Model definitions, inference, and evaluation script
├── model_config.json       # Transformer hyperparameters
├── model_config_rnn.json   # RNN hyperparameters
├── vocab.json              # Transformer vocabulary and special tokens
├── vocab_rnn.json          # RNN vocabulary and special tokens
├── transformer.pt          # Pretrained Transformer weights
├── rnn.pt                  # Pretrained RNN weights
└── report.pdf              # Write-up with plots, analysis, and observations
```

## Models

### RNN with Bahdanau Attention
- Embedding dimension: 128
- Hidden dimension: 512
- RNN layers: 2
- Optimizer: Adam (lr = 1e-4)
- Teacher forcing ratio: 0.5

### Transformer
- d_model: 128, nhead: 8, num_layers: 6
- dim_feedforward: 512, dropout: 0.1
- Shared embedding between encoder and decoder
- Sinusoidal positional encoding

## Requirements

- Python 3.8+
- PyTorch
- pandas
- numpy

## Usage

Run evaluation on a CSV test file (columns: `input_sequence`, `maze_type`):

```bash
# Transformer
python eval.py transformer.pt transformer test.csv predictions_transformer.csv

# RNN
python eval.py rnn.pt rnn test.csv predictions_rnn.csv
```

Arguments:
1. Path to pretrained model weights (`.pt`)
2. Model type: `rnn` or `transformer`
3. Path to input CSV
4. Path to output CSV (predictions written to `output_path` column)

> **Note:** Datasets are not included in this repository per assignment guidelines. Download maze data from the course resources and place locally for training/evaluation.

## Report

See `report.pdf` for training/validation curves, sequence accuracy and F1 metrics, and visualizations comparing RNN vs. Transformer predictions on sample mazes.

## References

- [Structured World Representations in Maze-Solving Transformers](https://arxiv.org/pdf/2312.02566)
- [Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau et al.)](https://arxiv.org/pdf/1409.0473)
- [Attention Is All You Need (Vaswani et al.)](https://arxiv.org/pdf/1706.03762)

## Course

COL774: Machine Learning — IIT Delhi
