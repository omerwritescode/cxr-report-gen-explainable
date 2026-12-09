"""Shared code for the v3 report generator.

v3 = frozen RAD-DINO image features (pre-computed and saved to disk)
     + Bio_ClinicalBERT decoder with cross-attention
     + optional "prompt" tokens built from a finding classifier's 14 probabilities.

Lives in a .py module (not a notebook cell) so Windows DataLoader workers can import it.
Used by 6a_raddino_features, 6b_reportgen_v3, 6c_evaluation_v3 and the Day 7 demo.
"""
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from transformers import BertConfig, BertLMHeadModel

LABELS = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
          'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
          'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Pleural Other',
          'Pneumonia', 'Pneumothorax', 'Support Devices']

RAD_DINO_NAME = "microsoft/rad-dino"
CLINICALBERT_NAME = "emilyalsentzer/Bio_ClinicalBERT"
FEAT_DIM = 768


# --------------------------------------------------------------------------- paths / images
def build_image_path(img_dir, subject_id, study_id, dicom_id):
    subj = f"p{str(subject_id)[:2]}/p{subject_id}"
    return os.path.join(img_dir, "files", subj, f"s{study_id}", f"{dicom_id}.jpg")


class RawImageDataset(Dataset):
    """Images -> RAD-DINO pixel tensors (used only for feature extraction)."""

    def __init__(self, df, img_dir, processor, indices=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.processor = processor
        self.indices = np.arange(len(self.df)) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = int(self.indices[k])
        row = self.df.iloc[i]
        img = Image.open(build_image_path(self.img_dir, row["subject_id"], row["study_id"], row["dicom_id"])).convert("RGB")
        pixels = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
        return pixels, i


def pool_raddino(last_hidden_state, grid):
    """(B, 1 + n*n, 768) -> (B, 1 + grid*grid, 768): keep CLS, average-pool the patch grid."""
    cls_tok = last_hidden_state[:, :1]
    patches = last_hidden_state[:, 1:]
    B, N, D = patches.shape
    n = int(round(math.sqrt(N)))
    assert n * n == N, f"unexpected number of patch tokens: {N}"
    patches = patches.reshape(B, n, n, D).permute(0, 3, 1, 2)
    pooled = F.adaptive_avg_pool2d(patches, grid).flatten(2).transpose(1, 2)
    return torch.cat([cls_tok, pooled], dim=1)


@torch.no_grad()
def extract_features(pil_images, rad_dino, processor, grid, device):
    """PIL images -> pooled RAD-DINO features (B, 1 + grid*grid, 768), float32 on CPU. Used by the demo."""
    pixels = processor(images=[im.convert("RGB") for im in pil_images], return_tensors="pt")["pixel_values"].to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        h = rad_dino(pixel_values=pixels).last_hidden_state
    return pool_raddino(h.float(), grid).cpu()


# --------------------------------------------------------------------------- finding classifier
def classifier_input(feats):
    """(N, T, 768) features -> (N, 1536): CLS token + mean of the pooled patch tokens."""
    feats = torch.as_tensor(feats, dtype=torch.float32)
    return torch.cat([feats[:, 0], feats[:, 1:].mean(dim=1)], dim=-1)


class FindingClassifier(nn.Module):
    """Small MLP on RAD-DINO features -> 14 finding logits."""

    def __init__(self, in_dim=2 * FEAT_DIM, hidden=512, n_labels=len(LABELS), dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_labels))

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------- dataset on saved features
class FeatureReportDataset(Dataset):
    """Row i of the CSV <-> row i of the saved feature array (and of the probability array)."""

    def __init__(self, csv_path, feat_path, tokenizer, max_length, probs_path=None):
        self.df = pd.read_csv(csv_path)
        self.feat_path = feat_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.probs = np.load(probs_path).astype(np.float32) if probs_path else None
        n_feats = np.load(feat_path, mmap_mode="r").shape[0]
        assert n_feats == len(self.df), f"{feat_path} has {n_feats} rows but {csv_path} has {len(self.df)}"
        if self.probs is not None:
            assert len(self.probs) == len(self.df), f"{probs_path} does not match {csv_path}"
        self._feats = None   # opened lazily inside each worker process

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        if self._feats is None:
            self._feats = np.load(self.feat_path, mmap_mode="r")
        feats = torch.from_numpy(np.asarray(self._feats[i], dtype=np.float32))
        probs = torch.from_numpy(self.probs[i]) if self.probs is not None else torch.zeros(0)

        enc = self.tokenizer(self.df.iloc[i]["findings"], max_length=self.max_length, padding="max_length",
                             truncation=True, return_tensors="pt")
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        return feats, probs, input_ids, attention_mask, labels


# --------------------------------------------------------------------------- report generator
class PromptEncoder(nn.Module):
    """One memory token per finding: finding embedding + p * 'present' + (1 - p) * 'absent'."""

    def __init__(self, n_labels=len(LABELS), hidden=768):
        super().__init__()
        self.finding = nn.Parameter(torch.randn(n_labels, hidden) * 0.02)
        self.present = nn.Parameter(torch.randn(n_labels, hidden) * 0.02)
        self.absent = nn.Parameter(torch.randn(n_labels, hidden) * 0.02)

    def forward(self, probs):                    # (B, 14) -> (B, 14, hidden)
        p = probs.unsqueeze(-1)
        return self.finding + p * self.present + (1 - p) * self.absent


class ReportGeneratorV3(nn.Module):
    def __init__(self, vocab_size, num_visual_tokens, use_prompts, clinicalbert_name=CLINICALBERT_NAME):
        super().__init__()
        self.use_prompts = use_prompts
        self.proj = nn.Linear(FEAT_DIM, 768)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_visual_tokens, 768))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.prompts = PromptEncoder() if use_prompts else None
        self.norm = nn.LayerNorm(768)

        cfg = BertConfig.from_pretrained(clinicalbert_name)
        cfg.is_decoder = True
        cfg.add_cross_attention = True          # cross-attention weights start random
        self.decoder = BertLMHeadModel.from_pretrained(clinicalbert_name, config=cfg)
        self.decoder.resize_token_embeddings(vocab_size)

    def new_params(self):
        """Parameters that start from scratch (get the higher learning rate)."""
        params = [self.proj.weight, self.proj.bias, self.pos_embed, self.norm.weight, self.norm.bias]
        if self.prompts is not None:
            params += list(self.prompts.parameters())
        params += [p for n, p in self.decoder.named_parameters() if "crossattention" in n]
        return params

    def pretrained_params(self):
        return [p for n, p in self.decoder.named_parameters() if "crossattention" not in n]

    def encode(self, feats, probs=None):
        memory = self.proj(feats) + self.pos_embed
        if self.use_prompts:
            memory = torch.cat([memory, self.prompts(probs)], dim=1)
        memory = self.norm(memory)
        return memory, torch.ones(memory.shape[:2], dtype=torch.long, device=memory.device)

    def forward(self, feats, probs, input_ids, attention_mask, labels):
        memory, memory_mask = self.encode(feats, probs)
        return self.decoder(input_ids=input_ids, attention_mask=attention_mask,
                            encoder_hidden_states=memory, encoder_attention_mask=memory_mask, labels=labels)


# --------------------------------------------------------------------------- decoding
@torch.no_grad()
def greedy_decode(model, memory, memory_mask, tokenizer, max_length):
    B = memory.size(0)
    generated = torch.full((B, 1), tokenizer.cls_token_id, dtype=torch.long, device=memory.device)
    finished = torch.zeros(B, dtype=torch.bool, device=memory.device)
    for _ in range(max_length):
        logits = model.decoder(input_ids=generated, attention_mask=torch.ones_like(generated),
                               encoder_hidden_states=memory, encoder_attention_mask=memory_mask).logits
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        nxt[finished] = tokenizer.pad_token_id
        generated = torch.cat([generated, nxt], dim=1)
        finished = finished | (nxt.squeeze(-1) == tokenizer.sep_token_id)
        if finished.all():
            break
    return [g[1:].tolist() for g in generated]


def _banned_ngram_tokens(tokens, n):
    if n <= 0 or len(tokens) < n:
        return []
    prefix = tuple(tokens[-(n - 1):]) if n > 1 else tuple()
    return [tokens[i + n - 1] for i in range(len(tokens) - n + 1) if tuple(tokens[i:i + n - 1]) == prefix]


@torch.no_grad()
def beam_decode(model, memory, memory_mask, tokenizer, max_length, num_beams=3, length_penalty=1.0, no_repeat_ngram=0):
    """Batched beam search, same rules as Hugging Face (see the Day 6 notebook)."""
    SEP, CLS, PAD = tokenizer.sep_token_id, tokenizer.cls_token_id, tokenizer.pad_token_id
    B, K, dev = memory.size(0), num_beams, memory.device
    memory, memory_mask = memory.repeat_interleave(K, dim=0), memory_mask.repeat_interleave(K, dim=0)
    seqs = torch.full((B * K, 1), CLS, dtype=torch.long, device=dev)
    beam_scores = torch.zeros(B, K, device=dev)
    beam_scores[:, 1:] = -1e9
    finished = [[] for _ in range(B)]
    done = [False] * B

    for _ in range(max_length):
        logits = model.decoder(input_ids=seqs, attention_mask=torch.ones_like(seqs),
                               encoder_hidden_states=memory, encoder_attention_mask=memory_mask).logits[:, -1, :]
        logp = F.log_softmax(logits.float(), dim=-1)
        logp[:, PAD] = -float("inf")
        logp[:, CLS] = -float("inf")
        if no_repeat_ngram:
            for r, toks in enumerate(seqs[:, 1:].tolist()):
                banned = _banned_ngram_tokens(toks, no_repeat_ngram)
                if banned:
                    logp[r, banned] = -float("inf")
        V = logp.size(-1)
        top_scores, top_idx = (beam_scores.view(-1, 1) + logp).view(B, K * V).topk(2 * K, dim=1)
        top_scores, top_idx = top_scores.tolist(), top_idx.tolist()

        cur_len = seqs.size(1)
        rows, new_scores = [], torch.full((B, K), -1e9, device=dev)
        for b in range(B):
            kept = 0
            if not done[b]:
                for rank, (s, idx) in enumerate(zip(top_scores[b], top_idx[b])):
                    src, tok = b * K + idx // V, idx % V
                    if tok == SEP:
                        if rank < K:
                            hyp = seqs[src, 1:].tolist()
                            finished[b].append((s / (len(hyp) + 1) ** length_penalty, hyp))
                            finished[b] = sorted(finished[b], key=lambda x: x[0], reverse=True)[:K]
                    else:
                        rows.append((src, tok))
                        new_scores[b, kept] = s
                        kept += 1
                    if kept == K:
                        break
                if len(finished[b]) == K and finished[b][-1][0] >= new_scores[b].max().item() / cur_len ** length_penalty:
                    done[b] = True
            while kept < K:
                rows.append((b * K, PAD))
                new_scores[b, kept] = -1e9
                kept += 1
        src_idx = torch.tensor([r[0] for r in rows], device=dev)
        toks = torch.tensor([r[1] for r in rows], device=dev).unsqueeze(1)
        seqs = torch.cat([seqs[src_idx], toks], dim=1)
        beam_scores = new_scores
        if all(done):
            break

    return [max(finished[b], key=lambda x: x[0])[1] if finished[b] else seqs[b * K, 1:].tolist() for b in range(B)]


def decode_text(ids, tokenizer):
    """Token ids -> text, stopping at the first [SEP]; drops [CLS]/[PAD]/-100, keeps [DEID]."""
    ids = ids.tolist() if torch.is_tensor(ids) else list(ids)
    out = []
    for t in ids:
        if t == tokenizer.sep_token_id:
            break
        if t in (tokenizer.cls_token_id, tokenizer.pad_token_id, -100):
            continue
        out.append(t)
    return tokenizer.decode(out, skip_special_tokens=False, clean_up_tokenization_spaces=True)


@torch.no_grad()
def generate_reports(model, feats, probs, tokenizer, max_length, num_beams=1, length_penalty=1.0, no_repeat_ngram=0):
    """feats (B, T, 768), probs (B, 14) or None -> list of report strings."""
    model.eval()
    memory, memory_mask = model.encode(feats, probs)
    if num_beams == 1:
        token_lists = greedy_decode(model, memory, memory_mask, tokenizer, max_length)
    else:
        token_lists = beam_decode(model, memory, memory_mask, tokenizer, max_length, num_beams=num_beams,
                                  length_penalty=length_penalty, no_repeat_ngram=no_repeat_ngram)
    return [decode_text(t, tokenizer) for t in token_lists]
