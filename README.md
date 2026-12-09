# Automated Chest X-Ray Report Generation with Explainable AI

**Repo:** `cxr-report-gen-explainable` | **Author:** Omer | **README last updated:** 9 Dec 2026

---

## 0. Handoff note (read this first, new Claude)

This README is the full state of a multi-session project built with earlier Claude sessions. Nothing here is assumed to be in your context, so treat this file as the source of truth.

- **Where we are (9 Dec 2026):** Days 1-5 are complete. Day 5 was retrained from scratch as **v2** (fixed text preprocessing, resumable training) and finished all 15 epochs. The best checkpoint is from **epoch 10, val_loss 1.1947**. The **Day 6 evaluation notebook (`6_evaluation.ipynb`) is built and smoke-tested but has not yet been run on the real model.** No Day 6 metrics exist yet.
- **Suggested first message:** *"Have you run `6_evaluation.ipynb`? If so, please share `day6_results.csv` and `day6_chexbert_per_class.csv`."*
- **Project docs may be stale.** `5_reportgen_clinicalbert_v2.ipynb` and `6_evaluation.ipynb` were delivered as downloads and may not have been added to this Project. Ask the user to upload them if you need the code.
- **The user ends sessions abruptly and returns later.** Training notebooks now checkpoint every epoch. Always check for checkpoints before retraining.
- **Working style that has worked well:**
  - Ask for exact file/column/path details instead of guessing. Several early bugs came from assumed schemas.
  - When the user asks for "the code for the last cell only", give only that cell.
  - When asked to "rebuild the notebook", deliver a complete `.ipynb`, not fragments.
  - The user shares screenshots and printed outputs and expects them to be read closely.
  - Be honest about what is verified vs inferred. Mark anything not recorded as "not recorded".
- **Data-use constraint:** MIMIC-CXR is PhysioNet credentialed data. Never suggest publishing weights, images, report text or patient-level CSVs (see Section 11).

---

## 1. Problem statement

Most open-source chest X-ray AI projects stop at **classification**: they output labels such as "Cardiomegaly: 0.82". Radiologists work in **free-text reports**, and a bare probability gives no reasoning and no visual evidence.

This project targets the gap between the two:

1. **Report generation:** produce a free-text radiology FINDINGS paragraph from a chest X-ray image.
2. **Explainability:** pair the model with Grad-CAM heatmaps so the user can see where the network looked.
3. **Honest evaluation:** report real quantitative numbers (BLEU/ROUGE/CIDEr, ClinicalBERT semantic similarity, CheXbert clinical F1, image-conditioning baselines) and document limitations rather than hide them.

**Deliverable:** a working pipeline and a Gradio/Streamlit demo showing image, generated report and Grad-CAM overlay together. It anchors the user's portfolio and internship applications.

**Fallback if report generation underperforms:** ship multi-label classification plus Grad-CAM as the core deliverable, and frame report generation honestly as a prototype.

---

## 2. Schedule

| Day | Scope | Status |
|---|---|---|
| 1 | Data acquisition and stratified subset | Complete (plus 6.5× expansion, Section 4) |
| 2 | PyTorch data pipeline | Complete (rerun on expanded data) |
| 3 | Baseline ResNet50 multi-label classifier | Complete. Expanded-data results now recorded (Section 5) |
| 4 | Grad-CAM explainability | Complete. Rerun observations recorded (Section 5) |
| 5 | Report generation head (ClinicalBERT decoder) | **Complete (v2)**: 15/15 epochs, best epoch 10, val_loss 1.1947 |
| 6 | Evaluation: BLEU/ROUGE/CIDEr, ClinicalBERT cosine, CheXbert F1, baselines | **Notebook built and smoke-tested; not yet run on the real model** |
| 7 | Gradio/Streamlit demo, results table, README polish | Not started |

There is no time constraint; the 7-day plan is a sequence, not a deadline.

**Session timeline:** Days 1-4 (earlier 2026) → dataset expansion and reruns of Days 2-4 (Aug 2026) → Day 5 v1 built and started (late Aug 2026), interrupted after 3 epochs → pause → resumed 7 Dec 2026 → Day 5 v2 trained (7-9 Dec) → Day 6 notebook built (9 Dec).

### Next steps
1. Run `6_evaluation.ipynb` and record the results here (Section 9).
2. Decide, based on Day 6, whether any retraining or ablation is worth it (Section 10).
3. Day 7 demo, final README, resume bullets.

---

## 3. Environment

- **Hardware:** Windows laptop ("Victus"), NVIDIA RTX 5050 laptop GPU (Blackwell), about 8 GB VRAM, 23.6 GB RAM
- **Shell/env:** Git Bash (MINGW64), Conda env `cxr_project`, registered as Jupyter kernel "Python 3.11 (CXR)"
  - ⚠️ The saved notebooks' metadata shows the default "Python 3 (ipykernel)" kernel on **Python 3.12.13**, not 3.11. Verify which env is actually in use before installing packages.
- **PyTorch:** **nightly `cu128` build** (stable `cu124`/`cu126` wheels do not support Blackwell). Recorded version: `2.12.0.dev20260408+cu128`.
- **Project root (Windows):** `D:\omer files\projects\NMIMS\cxr_project` (`IMG_DIR` in notebooks)

```bash
conda create -n cxr_project python=3.11 -y
conda activate cxr_project
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
pip install pandas numpy pillow tqdm jupyter notebook ipykernel opencv-python matplotlib transformers
pip install nltk rouge-score pycocoevalcap scikit-learn    # Day 6
python -m ipykernel install --user --name cxr_project --display-name "Python 3.11 (CXR)"
```

**Windows/Jupyter DataLoader rule:** for `num_workers>0`, any `Dataset` class must live in a standalone `.py` module, not inline in a notebook cell. Windows `spawn` multiprocessing cannot re-import classes from the notebook's `__main__`, and workers hang silently. This bit us twice (Day 3, then Day 5).

**Module file names (actual):** `cxr_dataset_3.py` (`CXRDataset`, `LABELS`) and `cxr_report_dataset_5.py` (`CXRReportDataset`, `build_image_path`). All current notebooks import these names. Older text calling them `cxr_dataset.py` / `cxr_report_dataset.py` is out of date.

**Harmless warnings:** "unauthenticated requests to the HF Hub" (optionally set `HF_TOKEN`); the transformers LOAD REPORT listing UNEXPECTED pooler/NSP keys and MISSING cross-attention keys when building the decoder (expected, see Section 6).

---

## 4. Dataset

- **Source:** [MIMIC-CXR-JPG v2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) (PhysioNet, credentialed access). Initially explored raw MIMIC-CXR DICOM (4.7 TB), then switched to the JPG version (570 GB total) with pre-converted JPGs and CheXpert-derived labels.
- **Reports:** `mimic-cxr-reports.zip` from the base MIMIC-CXR project (same `subject_id`/`study_id`/`dicom_id` scheme).
- **Filter:** frontal views only (`ViewPosition` in `PA`/`AP`): 243,334 frontal images available.
- **Labels:** CheXpert labels with **NaN and uncertain (-1) both mapped to 0** (treated as negative for simplicity).
- **Metadata folder** (`cxr_project/metadata/`): `IMAGE_FILENAMES`, `mimic-cxr-2.0.0-chexpert.csv.gz`, `mimic-cxr-2.0.0-metadata.csv.gz`, `mimic-cxr-2.0.0-split.csv.gz`, `mimic-cxr-reports.zip`.

### Two acquisition phases
- **Original subset (Day 1):** per-label cap 400, `TARGET_TOTAL=5000` → 5,537 train / 300 val / 300 test.
- **Expansion:** per-label cap 2,500, `TARGET_TOTAL=30000`, excluding already-downloaded `dicom_id`s → 30,687 new rows, merged with the reconstructed original sample (same `random_state=42`) and deduped → **36,224 train**. Val (300) and test (300) are unchanged. Done specifically so a ClinicalBERT decoder has enough data.
- **Splits:** train is drawn from MIMIC's official `train` split, val from `validate`, test from `test`. MIMIC's official split is believed to be patient-level, so subject overlap is unlikely. A one-line `subject_id` intersection check is still pending.
- **Download count:** 36,822 / 36,824 images across all splits. Two images returned a confirmed `404` from PhysioNet and were excluded (36,222/36,224 train found on disk).
- **Documentation bug (corrected earlier):** 36,824 is train + val + test combined, not train-only.

### CSV schema (`subset_train/val/test.csv`)
Columns include `dicom_id, subject_id, study_id, PerformedProcedureStepDescription, ViewPosition, Rows, Columns, StudyDate, StudyTime, ...CodeMeaning fields...,` the 14 CheXpert labels, and `split`. There is **no path column**. Paths are built from IDs:

```
image:  {IMG_DIR}/files/p{subject_id[:2]}/p{subject_id}/s{study_id}/{dicom_id}.jpg
report: {IMG_DIR}/metadata/mimic-cxr-reports/files/p{subject_id[:2]}/p{subject_id}/s{study_id}.txt
```

### The 14 labels
Atelectasis, Cardiomegaly, Consolidation, Edema, Enlarged Cardiomediastinum, Fracture, Lung Lesion, Lung Opacity, No Finding, Pleural Effusion, Pleural Other, Pneumonia, Pneumothorax, Support Devices.

### Label distribution, expanded 36,224 train set
| Label | Count | | Label | Count |
|---|---|---|---|---|
| Support Devices | 13,547 | | Pneumothorax | 3,648 |
| Pleural Effusion | 12,004 | | Enlarged Cardiomediastinum | 3,281 |
| Lung Opacity | 10,614 | | Lung Lesion | 3,021 |
| Atelectasis | 9,346 | | No Finding | 2,874 |
| Cardiomegaly | 8,948 | | Fracture | 2,740 |
| Edema | 6,335 | | Pleural Other | 1,555 |
| Pneumonia | 4,648 | | Consolidation | 3,949 |

### PhysioNet download notes
- `.netrc` is **unreliable** for HTTP Basic Auth with this `wget` build. Pass `--user`/`--password` explicitly, with the password read from a `chmod 600` file.
- Python `requests` and `curl -u` returned 403 (the browser "working" was cookie auth). `wget --user ... --ask-password` handles the 401 challenge correctly.
- Final command, 8 parallel workers:
```bash
WGET_PASS="$(cat ~/.physionet_pass)"
split -n l/8 urls.txt url_chunk_
for chunk in url_chunk_*; do
  wget --user=<physionet_username> --password="$WGET_PASS" \
    -i "$chunk" -x -nH --cut-dirs=3 -c --tries=3 --timeout=30 \
    -o "log_${chunk}.txt" &
done
wait
```

---

## 5. Days 2-4

### Day 2: Data pipeline
- `CXRDataset` maps IDs to nested JPG paths, filters missing files, resizes to 224×224, applies small rotation (5°) and mild color jitter (brightness/contrast 0.1), normalizes with ImageNet mean/std.
- **Deliberately no horizontal flip.** Chest X-rays are laterality-sensitive (dextrocardia, one-sided effusions).

### Day 3: Baseline classifier
- ResNet50 (ImageNet `IMAGENET1K_V2`), FC replaced with a 14-way output, `BCEWithLogitsLoss`, early stopping patience 4.
- **Original-subset results (5,537 images):**

| Run | Approach | Best val loss | Best epoch |
|---|---|---|---|
| v1 | Full fine-tune | 0.2960 | 1 (overfits fast) |
| v2 | Frozen backbone except `layer4` + `fc` | 0.3175 | 3 |

- **Expanded-data run (36,222 images), recovered from the notebook output:** v2 configuration (frozen except `layer4` + `fc`, 14,993,422 / 23,536,718 trainable), Adam **lr 2e-4**, `ReduceLROnPlateau(factor=0.5, patience=2)`, **batch 64**, 8/4 workers.

| Epoch | Train loss | Val loss | |
|---|---|---|---|
| 1 | 0.4018 | 0.2905 | saved |
| 2 | 0.3738 | 0.3092 | |
| 3 | 0.3587 | 0.3038 | |
| **4** | **0.3442** | **0.2872** | **best, saved** |
| 5 | 0.3269 | 0.2967 | |
| 6 | 0.3067 | 0.3199 | |
| 7 | 0.2845 | 0.3261 | |
| 8 | 0.2418 | 0.3586 | early stop |

  Best val loss **0.2872**, better than both original-subset runs. Train loss keeps falling while val rises after epoch 4 (overfitting). Epochs took about 390-423 s (6.5-7 min). **v1 (full fine-tune) was not rerun on the expanded data**; it remains an optional ablation.
- **DataLoader tuning** (from `num_workers=0` at 40-45 min/epoch): 4/2 → ~8 min, 6/3 → ~5 min, 8/4 → fastest. Capped at 8/4 because **RAM hit 89%** (20.9 / 23.6 GB). All loaders use `persistent_workers=True`, `pin_memory=True`.
- `best_model.pth` is a plain `state_dict` (ResNet50, `fc` → `nn.Linear(2048, 14)`) from this expanded-data run. It is the frozen image encoder for Day 5.

### Day 4: Grad-CAM
- Hooks on `model.layer4[-1]`; weights = mean gradients per channel; ReLU; resize to 224; min-max normalize. 12 random test samples (no fixed seed, so not reproducible) with overlay, top predicted class and confidence, and true labels. Output: `gradcam_samples.png`.
- **Original checkpoint findings:** strong localization for Pleural Effusion and Support Devices; weaker on Cardiomegaly; at least one sample fired on an annotation marker; confidences 0.23-0.93.
- **Expanded-data checkpoint, observations from the 12-panel figure** (a visual reading, not a radiological judgement):
  - Cardiomegaly improved: both Cardiomegaly predictions (0.71, 0.85) centre on the cardiac silhouette.
  - Pleural Effusion (0.82) highlights a lower zone; Support Devices heatmaps cover the mediastinum and upper chest broadly.
  - Weak cases remain: Atelectasis (0.26) fires near the clavicle and the image edge; one Pleural Effusion (0.59) shows scattered hot spots away from the bases.
  - Confidences range 0.26-0.92. "No Finding" was the top class for two samples at low confidence (0.30-0.33).

---

## 6. Day 5: Report generation head

### Notebooks (three files; only one is current)
| File | What it is |
|---|---|
| `5_report_generation_clinicalbert.ipynb` | Early draft. Inline dataset class (hangs on Windows) and imports `cxr_dataset`. **Never run; do not use.** |
| `5_reportgen_clinicalbert.ipynb` | **v1 run.** Interrupted after 3 epochs (Aug 2026). Kept for the record. |
| `5_reportgen_clinicalbert_v2.ipynb` | **v2, current.** Trained 15/15 epochs (Dec 2026). |

### Architecture (same in v1 and v2)
```
image (3×224×224)
  → ImageEncoder: frozen ResNet50 minus avgpool/fc, loaded from best_model.pth → (B, 2048, 7, 7)
  → VisualProjector: flatten to 49 tokens, Linear(2048→768) + learned positional embedding + LayerNorm → (B, 49, 768)
  → Bio_ClinicalBERT decoder: BertLMHeadModel with is_decoder=True, add_cross_attention=True
       cross-attends to the 49 visual tokens while generating text left-to-right
  → FINDINGS text
```
- **Model choice:** `emilyalsentzer/Bio_ClinicalBERT` (BioBERT further pretrained on MIMIC-III notes), not `medicalai/ClinicalBERT`.
- ClinicalBERT is an MLM encoder. `is_decoder=True` adds causal masking; `add_cross_attention=True` inserts cross-attention layers, which are **randomly initialized** (MISSING in the load report). Pooler/NSP weights are UNEXPECTED. Both are expected.
- ClinicalBERT has two separate roles: **decoder** (Day 5, trained) and **evaluation embedder** (Day 6, vanilla, inference only).
- **Whole decoder trainable** with differential learning rates; ResNet50 frozen. About 138M trainable / 162M total parameters.

### Report text pipeline
- Unzip `mimic-cxr-reports.zip`; regex-extract **FINDINGS**, falling back to **IMPRESSION**; drop rows with neither, with text of 10 characters or fewer, or with a missing image.
- **Rows kept:** train 33,636 / 36,224 (92.9%), val 280 / 300 (93.3%), test 262 / 300 (87.3%). Drop reasons were not separated.
- Tokenization: pad to max length, labels = input_ids with pad positions set to `-100`.

### v1 run (Aug 2026), superseded
- `MAX_REPORT_LEN=128`; `___` redaction blanks **deleted**, which left broken targets such as "in comparison with the study of ,".
- 3 of 15 epochs: val_loss 1.7097 → 1.5034 → **1.3861** (train 2.5208 → 1.8024 → 1.5987), then stopped manually. No resumable state was saved.
- Mid-run samples showed near-identical boilerplate openings for different patients.
- `best_report_model.pth` = v1 epoch-3 weights. Kept as a baseline only; it **cannot be loaded into the v2 model** (vocabulary differs).

### v2 changes
1. **Redaction blanks → `[DEID]` special token** (consecutive blanks collapsed). The token is added to the tokenizer and the decoder's embeddings are resized. Tokenizer saved to `report_tokenizer_v2/` (needed to load the model later).
2. **`MAX_REPORT_LEN` 128 → 192**, passed explicitly to the dataset (v1 silently used the dataset's default of 128).
3. **Resumable training:** `last_checkpoint_v2.pth` (model, optimizer, scheduler, epoch, best val loss, history, config) saved every epoch, written atomically (temp file + rename). Resume = restart kernel + Run All. Resuming is refused if batch size, epochs, max length, LRs, train size or vocab size changed.
4. **Per-epoch log** to `report_training_log_v2.csv` (losses, both LRs, minutes, best flag).
5. **bf16 autocast** (`USE_BF16`).
6. **Decoding fix:** sequences that already emitted `[SEP]` get padding, and decoding stops at the first `[SEP]`. v1's printouts leaked tokens generated after `[SEP]`.
7. Seeds fixed at 42; report CSVs renamed `report_v2_*.csv` and built once, then reused.

### v2 training configuration
| Setting | Value |
|---|---|
| Optimizer | AdamW, 3 param groups |
| LR, projector + cross-attention (random init) | 5e-4 |
| LR, pretrained ClinicalBERT weights | 2e-5 |
| Scheduler | `OneCycleLR`, total steps = 15 × 4,205 |
| Epochs / batch size | 15 / 8 |
| Grad clip | 1.0 |
| Precision | bf16 autocast |
| DataLoader | train 8 workers, val/test 4, persistent workers, pin_memory |
| Max report length | 192 tokens |
| Checkpoints | `best_report_model_v2.pth` (best val loss), `last_checkpoint_v2.pth` (resume) |

### v2 results (from `report_training_log_v2.csv`)
| Epoch | Train loss | Val loss | Best | Minutes |
|---|---|---|---|---|
| 1 | 2.5358 | 1.7229 | ✓ | 34.0 |
| 2 | 1.8038 | 1.5234 | ✓ | 31.8 |
| 3 | 1.6050 | 1.3974 | ✓ | 33.5 |
| 4 | 1.4630 | 1.3100 | ✓ | 32.0 |
| 5 | 1.3611 | 1.2551 | ✓ | 31.7 |
| 6 | 1.2837 | 1.2269 | ✓ | 32.6 |
| 7 | 1.2215 | 1.2166 | ✓ | 32.1 |
| 8 | 1.1654 | 1.1973 | ✓ | 31.7 |
| 9 | 1.1137 | 1.1979 | | 36.6 |
| **10** | **1.0650** | **1.1947** | **✓** | 33.0 |
| 11 | 1.0207 | 1.2049 | | 33.8 |
| 12 | 0.9824 | 1.2139 | | 32.5 |
| 13 | 0.9523 | 1.2173 | | 46.5 |
| 14 | 0.9313 | 1.2237 | | 60.0 |
| 15 | 0.9221 | 1.2258 | | 31.6 |

- **Best: epoch 10, val_loss 1.1947** → `best_report_model_v2.pth`.
- Val loss plateaued from epoch 8 and rose slightly after epoch 10 while train loss kept falling (mild overfitting). Epochs 11-15 (about 3.4 h) added nothing. **Add early stopping to any future run.**
- About 32 min/epoch, roughly 8.9 h total. Epochs 13-14 were slower around a stop/resume, which worked as designed.
- v1 and v2 val losses are **not directly comparable** (different targets, max length and vocabulary).

### v2 qualitative check (5 test samples, an impression only)
- **Big change from v1:** outputs now differ by patient. The model is using the image.
- **Strengths:** support devices and their changes (e.g. correctly "extubated", ET/NG tubes, central lines); broad patterns such as bibasilar opacities vs. a normal study.
- **Misses:** subtle, rare or unusually located findings (bilateral upper-lobe opacities placed behind the heart; an old healed rib fracture; hyperexpansion; cardiomegaly and effusion in one case).
- **Hallucinations:** "mild pulmonary edema" added in one case; "has been intubated" when the tube was already present.
- **Comparison-language hallucination (structural):** it writes "as compared to the previous radiograph … decreased" without ever seeing a prior image, because MIMIC reports talk this way. Document this as a limitation.
- **Decode artifact:** wordpiece decoding spaces punctuation ("4. 5 cm", "pre - existing"). Day 6 normalizes predictions and references identically before scoring.

---

## 7. Day 6: Evaluation (`6_evaluation.ipynb`)

**Status:** built 9 Dec 2026; smoke-tested end to end on stand-in data (random weights, fake images) with the real CheXbert weights. **Not yet run on the trained model. No metrics recorded.**

### What it does
- Loads `best_report_model_v2.pth` + `report_tokenizer_v2/` and evaluates the **full test set** (`report_v2_test.csv`, 262 reports).
- **Three decoding variants:** greedy; beam search (3 beams); beam search + no repeated 3-grams. Beam search is hand-written (custom encoder + BERT decoder). It follows Hugging Face's rules: `[SEP]` only counts if it ranks in the top-K, the best K finished hypotheses are kept, and the search stops when no live beam can beat the worst kept one. Length penalty 1.0. Unit-tested on toy models (beam beats greedy where expected; 3-gram blocking breaks loops).
- **Generation cache:** `day6_generations.csv`. Finished variants are skipped on re-run.
- **Metrics:**
  - Word overlap: corpus BLEU-1…4 (nltk), ROUGE-L (rouge-score), CIDEr (pycocoevalcap; skipped if not installed).
  - Semantic: cosine similarity of mean-pooled vanilla Bio_ClinicalBERT embeddings, reported against a reference-vs-reference floor (BERT embeddings are anisotropic, so the raw number alone means little).
  - **Clinical (CE):** CheXbert labels 14 findings in both the generated and reference text; positive = present or uncertain; micro/macro P/R/F1 over all 14 and over the top 5 (Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion). Per-finding table.
- **Image-conditioning baselines:** (a) **blank image**, one report from a mean-grey image used for every patient; (b) **shuffled references**, each prediction scored against another patient's report (fixed derangement).
- Also reports distinct outputs, mean length, and the share of reports using comparison language.
- **95% bootstrap CIs** (1,000 resamples) for ROUGE-L, cosine and CE14 micro-F1 of the best variant (chosen by CE14 micro-F1). Prints the 3 best and 3 worst reports.
- **Text normalization:** BLEU/ROUGE/CIDEr use lowercase alphanumeric tokens with `[DEID]` removed; CheXbert/embeddings use tidied readable text. References are the full untruncated FINDINGS/IMPRESSION text.

### Implementation decisions
- **CheXbert loaded directly** from the public `StanfordAIMI/RRG_scorers` Hugging Face repo (`chexbert.pth`, ~420 MB) with a 3-sentence sanity check (effusion detected, negation handled, support device detected). The `f1chexbert` pip package was **not** used: it passes `force_filename` to `hf_hub_download`, which newer `huggingface_hub` versions removed, and it swallows the error.
- References are labeled by CheXbert (not MIMIC's CheXpert CSV labels) so both sides use the same labeler.

### Outputs
`day6_generations.csv` (all predictions + per-report ROUGE-L/cosine; **contains MIMIC report text, never publish**), `day6_results.csv` (main table, aggregate), `day6_chexbert_per_class.csv` (per finding, aggregate).

### Rough scale for interpretation
Well-known MIMIC-CXR generators (e.g. R2Gen) report BLEU-4 around 0.10 and ROUGE-L around 0.28; clinical F1 ranges from roughly 0.3 for early models to about 0.5 for recent large ones. Different splits, sections and tokenization: a ballpark, not a leaderboard.

---

## 8. Project structure

```
cxr_project/
├── metadata/                          # MIMIC metadata + reports (restricted)
│   └── mimic-cxr-reports/files/pXX/p<subject_id>/s<study_id>.txt
├── files/p../p.../s.../*.jpg          # ~36,822 images (restricted)
├── subset_train.csv (36,224) / subset_val.csv (300) / subset_test.csv (300)
├── report_train/val/test.csv          # v1 report CSVs (33,636 / 280 / 262)
├── report_v2_train/val/test.csv       # v2 report CSVs ([DEID] cleaning)
├── cxr_dataset_3.py                   # CXRDataset + LABELS
├── cxr_report_dataset_5.py            # CXRReportDataset + build_image_path
├── best_model.pth                     # ResNet50 classifier, expanded data (~94 MB)
├── best_report_model.pth              # v1 report model, epoch 3 (baseline only)
├── best_report_model_v2.pth           # v2 report model, epoch 10  ← current
├── last_checkpoint_v2.pth             # v2 resume state (~2 GB; deletable now that training is done)
├── report_tokenizer_v2/               # Bio_ClinicalBERT tokenizer + [DEID]
├── report_training_log_v2.csv
├── day6_generations.csv / day6_results.csv / day6_chexbert_per_class.csv   # after Day 6 runs
├── gradcam_samples.png
├── urls.txt
├── .gitignore
└── README.md
```

**Notebooks:** `1_load_preprocess_split`, `2_data_pipeline`, `3_cnn_multi-label_classification`, `4_gradcam_on_cnn`, `5_reportgen_clinicalbert` (v1), `5_reportgen_clinicalbert_v2` (current), `6_evaluation`.

---

## 9. Results summary (fill in after Day 6)

| Component | Result |
|---|---|
| Classifier (ResNet50, v2 config, expanded data) | best val BCE loss 0.2872 (epoch 4) |
| Report generator (v2) | best val LM loss 1.1947 (epoch 10) |
| BLEU-4 / ROUGE-L / CIDEr | *pending Day 6* |
| ClinicalBERT cosine (vs. shuffled floor) | *pending Day 6* |
| CheXbert CE14 micro-F1 / CE5 micro-F1 | *pending Day 6* |
| Blank-image and shuffled-reference baselines | *pending Day 6* |

Do not cite any metric in the README, resume or demo until it has actually been computed.

---

## 10. Known issues and open items

**Resolved since the last README:** Day 5 training status; redaction-blank bug (`[DEID]`); truncation at 128 (now 192); weak image conditioning in v1 (v2 outputs differ by patient; Day 6 will quantify); Day 3 expanded results and Day 4 rerun findings now recorded.

**Open:**
1. **Day 6 not yet run.**
2. **Comparison-language hallucination:** the model writes prior-study comparisons without seeing a prior image. Day 6 measures how often. Possible mitigations: strip comparison sentences from targets, or condition on the prior image (out of scope).
3. **Mixed target types:** FINDINGS falls back to IMPRESSION, so targets blend two report styles (sample 0 of the qualitative check was a numbered IMPRESSION).
4. **Parsing coverage:** headers like "FINDINGS AND IMPRESSION:" may be dropped; drop reasons were never separated.
5. **Small val/test sets** (280 / 262): use Day 6's bootstrap CIs before claiming differences.
6. **Uncertain labels mapped to 0** in the classifier (Day 1 simplification).
7. **No early stopping** in Day 5 v2; add it to any retrain.
8. **Split hygiene:** confirm with a `subject_id` intersection check (likely fine, see Section 4).
9. **Python version mismatch** between the documented env (3.11) and notebook metadata (3.12.13).
10. **Grad-CAM samples unseeded**, so the figure is not reproducible.

### Optional ablations (only if Day 6 suggests they're worth it)
- Lightweight custom Transformer decoder baseline (d_model=256, 3 layers, 4 heads, word-level vocabulary).
- ClinicalBERT partial unfreeze (top layers + cross-attention only), mirroring the Day 3 v1/v2 comparison.
- Day 3 v1 (full fine-tune) on the expanded data.

---

## 11. Data use, model availability and repo hygiene

- **MIMIC-CXR-JPG is PhysioNet credentialed data.** The PhysioNet Credentialed Health Data License prohibits sharing access to restricted data with anyone else. PhysioNet's guidance treats MIMIC-CXR **derivatives** as covered too.
- **Model weights are not distributed.** The report generator was trained on MIMIC report text and can reproduce it, so its weights (and, conservatively, the classifier's) are treated as restricted derivatives. Weights stay on the author's machine plus a private backup. Anyone with PhysioNet access can reproduce them with this code.
- **Never commit:** `*.pth`, images (`files/`), `metadata/`, patient-level CSVs (`subset_*`, `report_*`, `report_v2_*`, `day6_generations.csv`), `urls.txt` and download logs.
- **Safe to publish:** code, notebooks **with outputs cleared** (notebooks 1, 5 and 6 print IDs or report text), `report_tokenizer_v2/`, and aggregate results (`report_training_log_v2.csv`, `day6_results.csv`, `day6_chexbert_per_class.csv`). Grad-CAM figures show MIMIC images: a few examples in a paper-style figure are common practice, but keep the full sample grid out of a public repo.
- **GitHub limits:** files over 100 MB are rejected (the push failure on 9 Dec). Git LFS would technically accept the checkpoints but is not used, for the data-use reasons above.
- **`.gitignore`** (in the repo root):
```gitignore
*.pth
*.pt
*.tmp
files/
metadata/
*.csv
urls.txt
url_chunk_*
log_url_chunk_*
!report_training_log_v2.csv
!day6_results.csv
!day6_chexbert_per_class.csv
.ipynb_checkpoints/
__pycache__/
```
- If `best_model.pth` (~94 MB, under the 100 MB limit) or any CSV was pushed before the `.gitignore` existed, remove it with `git rm --cached <file>`. It stays in history unless history is rewritten.

---

## 12. Key design decisions (running list)

- Frontal views only; NaN/uncertain labels → 0.
- No horizontal-flip augmentation (laterality matters clinically).
- Dataset expanded about 6.5× specifically to make a ClinicalBERT decoder viable.
- Classifier: v2 (frozen except `layer4`) used on the expanded data; best val 0.2872.
- `Dataset` classes live in standalone modules for Windows multi-worker DataLoaders; DataLoader tuning capped at 8/4 workers by RAM.
- ClinicalBERT used both as decoder (Day 5) and, separately, as evaluation embedder (Day 6).
- Decoder: Bio_ClinicalBERT, randomly initialized cross-attention, differential LRs (5e-4 new / 2e-5 pretrained), batch 8, 15 epochs, OneCycleLR, bf16.
- De-identification blanks kept as a `[DEID]` token rather than deleted; max report length 192.
- Every long training run checkpoints each epoch atomically and logs to CSV.
- Day 6: clinical accuracy via CheXbert (loaded directly, sanity-checked); image-conditioning measured with blank-image and shuffled-reference baselines; bootstrap CIs on the small test set.
- Weights and MIMIC-derived data are never published (PhysioNet data use agreement).

### Resume language check (Day 7)
Current resume bullets reference the original ~6,200-image subset. Update to the expanded dataset (36,224 train images; 33,636 report pairs) only once final results exist, cite only computed metrics, and remove any old language claiming `num_workers=0` as a hard constraint.
