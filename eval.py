import sys
import torch
import pandas as pd
import ast
import json
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import math
import random

class BahdanauAttention(nn.Module):

    def __init__(self, hidden_dim):
        
        super().__init__()
        
        self.W1 = nn.Linear(hidden_dim, hidden_dim)
        
        self.W2 = nn.Linear(hidden_dim, hidden_dim)
        
        self.V = nn.Linear(hidden_dim, 1)

    def forward(self, hidden, encoder_outputs, mask=None):

        hidden = hidden.unsqueeze(1).repeat(1, encoder_outputs.size(1), 1)
        
        energy = torch.tanh(self.W1(encoder_outputs) + self.W2(hidden))
        
        attention = self.V(energy).squeeze(2)
        
        if mask is not None:
            attention = attention.masked_fill(mask == 0, -1e10)
        
        attention_weights = F.softmax(attention, dim=1)
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, attention_weights


class EncoderRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.rnn = nn.RNN(embedding_dim,
            hidden_dim,num_layers=num_layers,
            batch_first=True,
            bidirectional=False)

    def forward(self, src, src_lengths):
        embedded = self.embedding(src)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, hidden = self.rnn(packed)

        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)

        return outputs, hidden


class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, attention, pad_idx):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.rnn = nn.RNN(embedding_dim + hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.attention = attention

        self.fc_out = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, input_token, hidden, encoder_outputs, mask=None):
        input_emb = self.embedding(input_token).unsqueeze(1)
        context, attn_weights = self.attention(hidden[-1], encoder_outputs, mask)
        context = context.unsqueeze(1)
        rnn_input = torch.cat((input_emb, context), dim=2)
        output, new_hidden = self.rnn(rnn_input, hidden)
        output = output.squeeze(1)
        pred = self.fc_out(torch.cat((output, context.squeeze(1)), dim=1))
        return pred, new_hidden, attn_weights


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, src_lengths, trg, teacher_forcing_ratio=0.5):
        batch_size = src.size(0)
        trg_len = trg.size(1)
        vocab_size = self.decoder.fc_out.out_features
        outputs = torch.zeros(batch_size, trg_len, vocab_size).to(self.device)
        encoder_outputs, hidden = self.encoder(src, src_lengths)
        input_token = trg[:, 0]
        
        for t in range(1, trg_len):
            output, hidden, _ = self.decoder(input_token, hidden, encoder_outputs)
            outputs[:, t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input_token = trg[:, t] if teacher_force else top1
        
        return outputs


# ========================================
# TRANSFORMER MODEL DEFINITIONS (from transformer.py)
# ========================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        seq_len = x.size(0)
        return x + self.pe[:seq_len]


class TransformerPathfinder(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, dim_feedforward, dropout, pad_idx, max_src_len, max_trg_len):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc = PositionalEncoding(d_model, max_len=max(max_src_len, max_trg_len)+10)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.out = nn.Linear(d_model, vocab_size)

    def make_src_mask(self, src):
        return (src == self.pad_idx)

    def make_tgt_mask(self, tgt_len):
        device = next(self.parameters()).device
        mask = torch.triu(torch.ones(tgt_len, tgt_len, device=device) * float('-inf'), diagonal=1)
        return mask

    def forward(self, src, src_lens, trg_in):
        batch, src_len = src.shape
        batch, tgt_len = trg_in.shape
        
        src_mask = None
        tgt_mask = self.make_tgt_mask(tgt_len)
        src_key_padding_mask = self.make_src_mask(src)
        tgt_key_padding_mask = (trg_in == self.pad_idx)
        
        src_emb = self.embedding(src) * math.sqrt(self.d_model)
        src_emb = src_emb.permute(1, 0, 2)
        src_emb = self.pos_enc(src_emb)
        
        trg_emb = self.embedding(trg_in) * math.sqrt(self.d_model)
        trg_emb = trg_emb.permute(1, 0, 2)
        trg_emb = self.pos_enc(trg_emb)
        
        memory = self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
        out = self.decoder(trg_emb, memory, tgt_mask=tgt_mask,
                          tgt_key_padding_mask=tgt_key_padding_mask,
                          memory_key_padding_mask=src_key_padding_mask)
        out = out.permute(1, 0, 2)
        logits = self.out(out)
        return logits


# ========================================
# GENERATION FUNCTIONS
# ========================================

def generate_rnn(model, src_tensor, src_len_tensor, max_len, start_idx, end_idx, device):
    """Generate path using RNN model"""
    model.eval()
    
    if src_tensor.dim() == 1:
        src = src_tensor.unsqueeze(0).to(device)
    else:
        src = src_tensor.to(device)
    src_len = src_len_tensor.to(device)
    
    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src, src_len)
        input_token = torch.tensor([start_idx], dtype=torch.long, device=device)
        generated = [start_idx]
        
        enc_len = encoder_outputs.size(1)
        mask = (torch.arange(enc_len, device=device).unsqueeze(0) < src_len.unsqueeze(1)).to(device)
        
        for _ in range(max_len):
            pred_logits, hidden, _ = model.decoder(input_token, hidden, encoder_outputs, mask)
            next_token = pred_logits.argmax(dim=1).item()
            generated.append(next_token)
            input_token = torch.tensor([next_token], dtype=torch.long, device=device)
            if end_idx is not None and next_token == end_idx:
                break
    
    return generated


def greedy_decode_transformer(model, src, src_len, max_len, sos_idx, eos_idx, path_end_idx, pad_idx):
    """Generate path using Transformer model"""
    model.eval()
    device = next(model.parameters()).device
    
    src_key_padding_mask = (src == pad_idx)
    src_emb = model.embedding(src) * math.sqrt(model.d_model)
    src_emb = model.pos_enc(src_emb.permute(1, 0, 2))
    memory = model.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
    
    generated = [sos_idx]
    
    with torch.no_grad():
        for t in range(max_len):
            tgt = torch.tensor(generated, dtype=torch.long).unsqueeze(1).to(device)
            tgt_len = tgt.size(0)
            
            tgt_mask = model.make_tgt_mask(tgt_len)
            tgt_emb = model.embedding(tgt) * math.sqrt(model.d_model)
            tgt_emb = model.pos_enc(tgt_emb)
            
            out = model.decoder(
                tgt=tgt_emb,
                memory=memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=None,
                memory_key_padding_mask=src_key_padding_mask
            )
            
            logits = model.out(out[-1])
            next_tok = logits.argmax(dim=-1).item()
            generated.append(next_tok)
            
            if next_tok in (eos_idx, path_end_idx):
                break
    
    return generated


# ========================================
# UTILITY FUNCTIONS
# ========================================

def load_vocab(vocab_path):
    """Load vocabulary from JSON file"""
    with open(vocab_path, 'r') as f:
        vocab_data = json.load(f)
    
    vocab_data['idx_to_token'] = {int(k): v for k, v in vocab_data['idx_to_token'].items()}
    return vocab_data


def encode_sequence(seq, max_len, token_to_idx, pad_idx, unk_idx):
    """Encode sequence to indices"""
    ids = [token_to_idx.get(tok, unk_idx) for tok in seq]
    if len(ids) < max_len:
        ids = ids + [pad_idx] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    return ids


def decode_generated_ids(gen_ids, idx_to_token, sos_token='<SOS>', eos_token='<EOS>', path_end_token='<PATH_END>'):
    """Decode generated IDs to tokens, removing special tokens"""
    toks = [idx_to_token[i] for i in gen_ids]
    
    # Remove leading SOS
    if toks and toks[0] == sos_token:
        toks = toks[1:]
    
    # Handle termination tokens
    for i, tok in enumerate(toks):
        if tok == eos_token:
            return toks[:i]
        elif tok == path_end_token:
            return toks[:i+1]
    
    return toks


# ========================================
# MAIN EVALUATION FUNCTION
# ========================================

def evaluate_model(model_path, model_type, data_path, output_path):
    """
    Main evaluation function
    
    Args:
        model_path: Path to saved model weights
        model_type: 'rnn' or 'transformer'
        data_path: Path to input CSV
        output_path: Path to save output CSV
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load vocabulary (assumes vocab.json is in same directory as model weights)
    import os
    if model_type == 'rnn':
        vocab_path = 'vocab_rnn.json'
    elif model_type == 'transformer':
        vocab_path = 'vocab.json'
        
    print(f"Loading vocabulary from: {vocab_path}")
    vocab_data = load_vocab(vocab_path)

    token_to_idx = vocab_data['token_to_idx']
    idx_to_token = vocab_data['idx_to_token']
    special_tokens = vocab_data['special_tokens']
    max_src_len = vocab_data['max_lengths']['MAX_SRC_LEN']
    max_trg_len = vocab_data['max_lengths']['MAX_TRG_LEN']
    
    PAD_IDX = special_tokens['PAD_IDX']
    UNK_IDX = special_tokens['UNK_IDX']
    SOS_IDX = special_tokens['SOS_IDX']
    EOS_IDX = special_tokens['EOS_IDX']
    PATH_END_IDX = special_tokens.get('PATH_END_IDX', EOS_IDX)  # Use EOS_IDX as fallback
    
    vocab_size = len(vocab_data['vocab'])
    
    print(f"Vocab size: {vocab_size}")
    print(f"Max source length: {max_src_len}")
    print(f"Max target length: {max_trg_len}")
    
    # Load model config
    if model_type == 'rnn':
        config_path = 'model_config_rnn.json'
    elif model_type == 'transformer':
        config_path = 'model_config.json'

    with open(config_path, 'r') as f:
        model_config = json.load(f)
    
    # Initialize model based on type
    if model_type == 'rnn':
        print("Loading RNN model...")
        encoder = EncoderRNN(
            vocab_size=vocab_size,
            embedding_dim=model_config.get('embedding_dim', 128),
            hidden_dim=model_config.get('hidden_dim', 512),
            num_layers=model_config.get('num_layers', 2),
            pad_idx=PAD_IDX
        )
        decoder = DecoderRNN(
            vocab_size=vocab_size,
            embedding_dim=model_config.get('embedding_dim', 128),
            hidden_dim=model_config.get('hidden_dim', 512),
            num_layers=model_config.get('num_layers', 2),
            attention=BahdanauAttention(model_config.get('hidden_dim', 512)),
            pad_idx=PAD_IDX
        )
        model = Seq2Seq(encoder, decoder, device)
        
    elif model_type == 'transformer':
        print("Loading Transformer model...")
        model = TransformerPathfinder(
            vocab_size=vocab_size,
            d_model=model_config.get('d_model', 128),
            nhead=model_config.get('nhead', 8),
            num_layers=model_config.get('num_layers', 6),
            dim_feedforward=model_config.get('dim_feedforward', 512),
            dropout=model_config.get('dropout', 0.1),
            pad_idx=PAD_IDX,
            max_src_len=max_src_len,
            max_trg_len=max_trg_len
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Must be 'rnn' or 'transformer'")
    
    # Load weights
    print(f"Loading model weights from: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print("Model loaded successfully!")
    
    # Load test data
    print(f"Loading test data from: {data_path}")
    test_df = pd.read_csv(data_path)
    test_df["input_sequence"] = test_df["input_sequence"].apply(ast.literal_eval)
    print(f"Loaded {len(test_df)} test samples")
    
    # Generate predictions
    predictions = []
    print("Generating predictions...")
    
    for idx in range(len(test_df)):
        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(test_df)} samples")
        
        input_seq = test_df.iloc[idx]["input_sequence"]
        
        # Encode input
        src_ids = encode_sequence(input_seq, max_src_len, token_to_idx, PAD_IDX, UNK_IDX)
        src = torch.tensor([src_ids], dtype=torch.long).to(device)
        src_len = torch.tensor([(torch.tensor(src_ids) != PAD_IDX).sum()], dtype=torch.long).to(device)
        
        # Generate based on model type
        if model_type == 'rnn':
            # For RNN: max_output_len from config, or use max_trg_len + 2
            max_output_len = model_config.get('max_output_len', max_trg_len + 2)
            gen_ids = generate_rnn(
                model, src, src_len, max_output_len, SOS_IDX, EOS_IDX, device
            )
        else:  # transformer
            gen_ids = greedy_decode_transformer(
                model, src, src_len, max_trg_len + 5, SOS_IDX, EOS_IDX, PATH_END_IDX, PAD_IDX
            )
        
        # Decode to tokens
        pred_tokens = decode_generated_ids(gen_ids, idx_to_token)
        predictions.append(pred_tokens)
    
    print("All predictions generated!")
    
    # Create output dataframe
    output_df = test_df.copy()
    output_df["output_path"] = predictions
    
    # Save output
    print(f"Saving predictions to: {output_path}")
    output_df.to_csv(output_path, index=False)
    print("Done!")


# ========================================
# MAIN ENTRY POINT
# ========================================

if __name__ == '__main__':
    if len(sys.argv) != 5:
        print("Usage: python eval.py <model_path> <model_type> <data_path> <output_path>")
        print("  model_path: Path to saved model weights (.pt file)")
        print("  model_type: Type of model ('rnn' or 'transformer')")
        print("  data_path: Path to input CSV file")
        print("  output_path: Path to save output CSV file")
        sys.exit(1)
    
    model_path = sys.argv[1]
    model_type = sys.argv[2]
    data_path = sys.argv[3]
    output_path = sys.argv[4]
    
    # Validate model type
    if model_type not in ['rnn', 'transformer']:
        print(f"Error: model_type must be 'rnn' or 'transformer', got '{model_type}'")
        sys.exit(1)
    
    # Run evaluation
    evaluate_model(model_path, model_type, data_path, output_path)