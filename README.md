# Automated Chest X-Ray Report Generation with Explainable AI

Generates a free-text radiology **findings report** from a frontal chest X-ray and shows **visual evidence** for it: Grad-CAM heatmaps for each finding, and a cross-attention map for every generated sentence. Trained and evaluated on MIMIC-CXR-JPG, with a clinical-accuracy evaluation that includes image-conditioning baselines and bootstrap confidence intervals.

> ⚠️ Research and educational project. **Not a medical device and not for clinical use.**

---

## Highlights

- **End-to-end pipeline:** data curation from MIMIC-CXR-JPG → ResNet50 multi-label classifier → Grad-CAM → image-conditioned Bio_ClinicalBERT report generator → evaluation → local Gradio demo.
- **The model reads the image:** CheXbert clinical F1 of **0.478** (95% CI 0.443–0.512) over 14 findings, about **2.4× a blank-image baseline** (0.199) and well above the same reports scored against other patients (0.323).
- **Two kinds of explanation:** Grad-CAM on the classifier, and **sentence-level cross-attention maps** linking each generated sentence to image regions.
- **Honest evaluation:** clinical metrics alongside BLEU/ROUGE/CIDEr, image-conditioning baselines, bootstrap CIs, per-finding results and a documented list of failure modes.
- **Built on a laptop:** a single RTX 5050 laptop GPU (8 GB VRAM).

---

## Contents

1. [Motivation](#motivation)
2. [Pipeline](#pipeline)
3. [Dataset](#dataset)
4. [Method](#method)
5. [Results](#results)
6. [Explainability](#explainability)
7. [Demo](#demo)
8. [Limitations](#limitations)
9. [Future work](#future-work)
10. [Repository structure](#repository-structure)
11. [Reproducing the project](#reproducing-the-project)
12. [Data use and model availability](#data-use-and-model-availability)
13. [References](#references)

---

## Motivation

Most open-source chest X-ray models stop at classification: they output labels such as "Cardiomegaly: 0.82". Radiologists work with **free-text reports**, and a bare probability gives neither reasoning nor visual evidence. This project generates the report text itself, attaches visual evidence to it, and measures how often the report is clinically correct, not just how many words it shares with the radiologist's report.

---

## Pipeline

```mermaid
flowchart LR
    A["Frontal chest X-ray<br/>(resized to 224×224)"] --> B["ResNet50 backbone<br/>(trained as 14-finding classifier, then frozen)"]
    B --> C["Visual projector<br/>7×7 grid → 49 tokens × 768"]
    C --> D["Bio_ClinicalBERT decoder<br/>causal self-attention + cross-attention"]
    D --> E["Generated findings report"]
    B --> F["Classifier head<br/>14 finding probabilities"]
    F --> G["Grad-CAM per finding"]
    D --> H["Cross-attention map<br/>per generated sentence"]
```

| Stage | Notebook / file | Output |
|---|---|---|
| 1. Data curation | `1_load_preprocess_split.ipynb` | stratified subset CSVs, download list |
| 2. Data pipeline | `2_data_pipeline.ipynb`, `cxr_dataset_3.py` | PyTorch dataset and loaders |
| 3. Classifier | `3_cnn_multi-label_classification.ipynb` | ResNet50, 14 findings (`best_model.pth`) |
| 4. Grad-CAM | `4_gradcam_on_cnn.ipynb` | heatmaps for test images |
| 5. Report generator | `5_reportgen_clinicalbert_v2.ipynb`, `cxr_report_dataset_5.py` | report model (`best_report_model_v2.pth`) |
| 6. Evaluation | `6_evaluation.ipynb` | `day6_results.csv`, `day6_chexbert_per_class.csv` |
| 7. Demo | `app.py`, `cxr_v2_model.py` | local Gradio app |

---

## Dataset

- **Source:** [MIMIC-CXR-JPG v2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) with reports from [MIMIC-CXR](https://physionet.org/content/mimic-cxr/) (PhysioNet credentialed access).
- **Views:** frontal only (PA/AP), 243,334 frontal images available.
- **Labels:** the 14 CheXpert labels provided with MIMIC-CXR-JPG. For classifier training, missing and uncertain labels were treated as negative.
- **Training subset:** a label-stratified sample from the official **train** split (up to 2,500 positives per finding, topped up at random), designed to over-represent rarer findings. This gave **36,224 training images**.
- **Validation / test:** 300 random images each from the official **validate** and **test** splits, so they follow the natural distribution.
- **Report text:** the FINDINGS section (falling back to IMPRESSION when FINDINGS is absent) was extracted with regular expressions. De-identification blanks (`___`) are kept as a dedicated `[DEID]` token rather than deleted, so sentences stay grammatical.
- **Image–report pairs after filtering:** **33,636 train / 280 validation / 262 test**.

| Finding | Train images | | Finding | Train images |
|---|---|---|---|---|
| Support Devices | 13,547 | | Pneumothorax | 3,648 |
| Pleural Effusion | 12,004 | | Enlarged Cardiomediastinum | 3,281 |
| Lung Opacity | 10,614 | | Lung Lesion | 3,021 |
| Atelectasis | 9,346 | | No Finding | 2,874 |
| Cardiomegaly | 8,948 | | Fracture | 2,740 |
| Edema | 6,335 | | Pleural Other | 1,555 |
| Pneumonia | 4,648 | | Consolidation | 3,949 |

---

## Method

### Image classifier (stage 3)
- ResNet50 (ImageNet weights) with a 14-way head and `BCEWithLogitsLoss`.
- **Fine-tuning:** only `layer4` and the head are fine-tuned (15.0M of 23.5M parameters trainable). On the original smaller subset this was more stable than full fine-tuning, which overfit after one epoch.
- **Training:** Adam (lr 2e-4), `ReduceLROnPlateau`, batch 64, early stopping. Best validation loss **0.2872** (epoch 4).
- **Augmentation:** 224×224 resize, ±5° rotation and mild brightness/contrast jitter. **No horizontal flips**, because laterality matters clinically (e.g. one-sided effusions, dextrocardia).

### Report generator (stage 5)
- **Encoder:** the classifier's ResNet50 backbone, **frozen**. Its 7×7×2048 `layer4` feature map is flattened into 49 visual tokens, projected to 768 dimensions with learned positional embeddings and LayerNorm.
- **Decoder:** [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) converted into a decoder (`is_decoder=True`, causal masking) with **newly initialised cross-attention** in all 12 layers (`add_cross_attention=True`). It writes the report token by token while attending to the 49 visual tokens.
- **Training:**
  - next-token cross-entropy, AdamW with differential learning rates (5e-4 for the projector and cross-attention, 2e-5 for the pretrained BERT weights);
  - OneCycleLR, batch 8, gradient clipping 1.0, bf16 mixed precision;
  - reports up to 192 tokens;
  - 15 epochs, about 32 min per epoch on the laptop GPU.
- **Best checkpoint:** epoch 10, validation loss **1.1947**. Validation loss plateaued from epoch 8 and rose slightly afterwards.
- **Decoding:** beam search with 3 beams (greedy also evaluated).

### Evaluation (stage 6)
Evaluation covers all 262 test reports. Predictions and references are normalised identically before scoring.

| Question | Metric |
|---|---|
| Does the wording overlap with the radiologist's? | BLEU-1…4, ROUGE-L, CIDEr |
| Does it mean something similar? | Cosine similarity of Bio_ClinicalBERT embeddings |
| Is it **clinically** right? | [CheXbert](https://arxiv.org/abs/2004.09167) labels 14 findings in both reports → precision / recall / F1 (positive = present or uncertain); micro and macro, over all 14 findings (CE14) and the 5 most common (CE5) |
| Does the model actually use the image? | **Shuffled references** (each prediction scored against another patient's report) and **blank image** (one report from a grey image, used for every patient) |
| How noisy are the numbers? | 95% bootstrap confidence intervals (1,000 resamples) |

---

## Results

Test set: 262 image–report pairs.

### Main results

| Setting | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | CE14 micro-P | CE14 micro-R | **CE14 micro-F1** | CE14 macro-F1 | **CE5 micro-F1** |
|---|---|---|---|---|---|---|---|---|---|
| Greedy decoding | 0.233 | 0.059 | 0.220 | 0.116 | 0.518 | 0.410 | 0.458 | 0.296 | 0.515 |
| **Beam search (3 beams)** | **0.255** | **0.069** | **0.225** | **0.179** | 0.507 | **0.452** | **0.478** | 0.296 | **0.571** |
| Beam search + no repeated 3-grams | 0.254 | 0.069 | 0.224 | 0.170 | 0.503 | 0.450 | 0.475 | 0.289 | 0.566 |
| *Baseline: beam 3, shuffled references* | 0.213 | 0.038 | 0.176 | 0.064 | 0.342 | 0.305 | 0.323 | 0.188 | 0.387 |
| *Baseline: blank image* | 0.191 | 0.036 | 0.206 | 0.034 | 0.397 | 0.133 | 0.199 | 0.041 | 0.307 |

**95% bootstrap CIs (beam 3):** CE14 micro-F1 0.478 (0.443–0.512); ROUGE-L 0.2245 (0.2107–0.2375).

**What this shows**
- **The reports depend on the image.** Clinical F1 is about 2.4× the blank-image baseline and well above the shuffled-reference baseline, and both baselines sit far outside the confidence interval.
- **Word-overlap metrics barely separate good reports from generic ones.** One generic blank-image report scores ROUGE-L 0.206, close to the model's 0.225. ClinicalBERT cosine similarity was 0.951–0.956 in every setting (real, shuffled, blank), so it isn't informative here. This is why clinical F1 is the headline metric.
- **Beam search scores best** on almost every metric. Its clinical advantage over greedy is within the confidence interval, so it isn't established.
- **Reports are short.** Generated reports average 43 words against 59 for radiologists. BLEU's brevity penalty for that ratio is 0.69; without it, BLEU-4 would be about 0.10. Much of the BLEU gap therefore comes from length rather than wording.

### Per finding (beam 3)

| Finding | In reference reports | Predicted | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Support Devices | 112 | 83 | 0.795 | 0.589 | **0.677** |
| Cardiomegaly | 114 | 154 | 0.552 | 0.746 | **0.634** |
| Edema | 81 | 75 | 0.653 | 0.605 | **0.628** |
| Pleural Effusion | 104 | 99 | 0.616 | 0.587 | **0.601** |
| Atelectasis | 87 | 91 | 0.451 | 0.471 | 0.461 |
| No Finding | 19 | 55 | 0.200 | 0.579 | 0.297 |
| Pneumonia | 49 | 64 | 0.234 | 0.306 | 0.265 |
| Lung Opacity | 89 | 45 | 0.378 | 0.191 | 0.254 |
| Consolidation | 29 | 3 | 1.000 | 0.103 | 0.188 |
| Enlarged Cardiomediastinum | 63 | 23 | 0.261 | 0.095 | 0.140 |
| Lung Lesion | 12 | 0 | 0.000 | 0.000 | 0.000 |
| Pleural Other | 9 | 3 | 0.000 | 0.000 | 0.000 |
| Pneumothorax | 8 | 1 | 0.000 | 0.000 | 0.000 |
| Fracture | 7 | 2 | 0.000 | 0.000 | 0.000 |

The model is reasonably reliable on the four most common findings and weak on rare ones (macro-F1 0.296 vs micro-F1 0.478).

### Output statistics

| Text | Distinct reports (of 262) | Mean words | Mentions a prior study |
|---|---|---|---|
| Radiologist (reference) | 258 | 59.4 | 73.3% |
| Greedy | 226 | 39.6 | 67.6% |
| Beam search (3 beams) | 189 | 43.3 | 71.4% |

### Context

Published MIMIC-CXR report generators such as R2Gen report BLEU-4 around 0.10 and ROUGE-L around 0.28, and train on the full MIMIC-CXR training set (roughly 8× the 33.6k reports used here). Splits, report sections, tokenisation and labeller settings all differ, so these numbers indicate scale, not a ranking. A fair summary: **clinically meaningful and clearly image-conditioned, with lower word overlap than published models trained on far more data.**

---

## Explainability

The demo and notebooks provide two complementary kinds of visual evidence:

1. **Grad-CAM on the classifier** (`layer4` of the ResNet50, per finding). This shows which image regions drove the classifier's score for a chosen finding. It explains the **classifier**, whose backbone is also the report model's frozen image encoder.
2. **Sentence-level cross-attention maps.** After a report is generated, one teacher-forced pass collects the decoder's cross-attention over the 7×7 image grid, averaged over all layers and heads and over each sentence's tokens. This shows where the **report decoder** attended while writing each sentence, linking text to image regions directly. Attention maps are indicative, not proof of causal reasoning.

**Qualitative Grad-CAM observations** (visual reading of 12 test images, not a radiological assessment): Cardiomegaly maps centre on the cardiac silhouette, Pleural Effusion maps on the lower zones, and Support Devices maps on the mediastinum and upper chest. Some low-confidence predictions (e.g. atelectasis) highlight image edges or regions unrelated to the finding.

---

## Demo

A local Gradio app (`app.py`) takes a frontal chest X-ray and shows:
- the generated report (beam search or greedy);
- the classifier's probabilities for the 14 findings;
- a Grad-CAM overlay for any selected finding;
- a cross-attention map for each generated sentence;
- for local test-set images, the radiologist's report alongside, for comparison;
- a built-in summary of the evaluation results and known weaknesses.

<!-- Screenshot: add one taken with an openly licensed chest X-ray, not a MIMIC image, e.g.
![Demo](assets/demo.png) -->

```bash
conda activate cxr_project
pip install gradio
python app.py          # opens http://127.0.0.1:7860
```

The app needs the trained checkpoints (see [Data use and model availability](#data-use-and-model-availability)) and is meant to run **locally only**.

---

## Limitations

- **Pneumothorax is almost never reported** (1 positive prediction against 8 test cases), which is clinically the most serious gap. Lung lesions, fractures and "pleural other" are also missed (F1 = 0, but only 7–12 test cases each).
- **Under-calls** lung opacity, consolidation and an enlarged cardiomediastinum. **Over-calls** cardiomegaly and "no finding", likely partly because the training subset over-represents disease while the test set does not.
- **Short, fairly generic reports:** about 27% shorter than radiologists' reports. Beam search produced 189 distinct reports for 262 images.
- **Prior-study language without a prior study:** about 71% of generated reports compare with a previous exam, matching how MIMIC reports are written. The model never sees a prior image, so for first studies these statements are made up.
- **Resolution:** images are downscaled from roughly 2,500–3,000 px to 224×224, so small findings can disappear.
- **Small, single-institution test set** (262 reports from one hospital system); confidence intervals are wide (about ±0.035 on CE14 micro-F1).
- **Evaluation choices:** beam search was selected using test-set scores (no separate validation-based selection), and CheXbert labels are themselves imperfect.
- **Compute:** training was limited by an 8 GB laptop GPU and disk space, which constrained resolution, model size and the amount of training data.

---

## Future work

The `future_work/` folder holds an upgrade that was designed and smoke-tested on dummy data but **not trained**, because of hardware and time limits. `future_work/future_work_notes.txt` explains it in detail.

- **RAD-DINO image features:** replace the ResNet50 with the chest-X-ray-pretrained [RAD-DINO](https://huggingface.co/microsoft/rad-dino) encoder at 518 px, with features computed once and cached.
- **Classifier-guided generation:** feed a finding classifier's probabilities to the decoder as prompt tokens (in the spirit of PromptMRG), aimed at the under- and over-called findings above.
- **Other directions:** more training data (the full MIMIC-CXR training split), tuning the beam-search length penalty on the validation set to fix short reports, higher input resolution, and conditioning on prior studies to ground comparison statements.

---

## Repository structure

```
├── 1_load_preprocess_split.ipynb          # subset selection, splits, download list
├── 2_data_pipeline.ipynb                  # dataset / dataloaders
├── 3_cnn_multi-label_classification.ipynb # ResNet50 classifier
├── 4_gradcam_on_cnn.ipynb                 # Grad-CAM
├── 5_reportgen_clinicalbert_v2.ipynb      # report generator (final model)
├── 6_evaluation.ipynb                     # evaluation
├── cxr_dataset_3.py                       # image dataset + label list
├── cxr_report_dataset_5.py                # image–report dataset
├── cxr_v2_model.py                        # inference: model, decoding, Grad-CAM, attention maps
├── app.py                                 # local Gradio demo
├── report_tokenizer_v2/                   # Bio_ClinicalBERT tokenizer + [DEID] token
├── report_training_log_v2.csv             # per-epoch training log
├── day6_results.csv                       # evaluation results (aggregate)
├── day6_chexbert_per_class.csv            # per-finding results (aggregate)
├── future_work/                           # designed but untrained v3 upgrade
└── README.md
```

Earlier development notebooks for the report generator may also be present. `5_reportgen_clinicalbert_v2.ipynb` is the final version.

---

## Reproducing the project

**Requirements**
- Credentialed PhysioNet access to MIMIC-CXR-JPG and MIMIC-CXR (for the reports).
- An NVIDIA GPU. Development used an RTX 5050 laptop GPU (8 GB VRAM) with 23.6 GB RAM.

**Environment**
```bash
conda create -n cxr_project python=3.11 -y
conda activate cxr_project
# Blackwell GPUs (RTX 50-series) need a CUDA 12.8 build of PyTorch; use the standard build otherwise
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
pip install pandas numpy pillow tqdm jupyter ipykernel opencv-python matplotlib transformers
pip install nltk rouge-score pycocoevalcap scikit-learn gradio
```

**Steps**
1. Download the MIMIC-CXR-JPG metadata (`mimic-cxr-2.0.0-{metadata,chexpert,split}.csv.gz`) and `mimic-cxr-reports.zip` into `metadata/`.
2. Run `1_load_preprocess_split.ipynb` to build the subset CSVs and `urls.txt`. Download the images with `wget`, passing `--user`/`--password` explicitly; splitting `urls.txt` across 8 parallel `wget` processes speeds this up considerably.
3. Set `IMG_DIR` at the top of each notebook (and in `app.py`) to the project folder.
4. Run notebooks 2 → 6 in order. Approximate times on the laptop GPU: classifier about 7 min/epoch; report generator about 32 min/epoch (about 9 h for 15 epochs; training resumes automatically from the last saved epoch if interrupted).
5. Run `python app.py` for the demo.

**Practical notes**
- On Windows, any `Dataset` used with `num_workers > 0` must live in a `.py` module, not a notebook cell, or the workers hang silently.
- If importing Gradio fails with an SSL `FileNotFoundError`, the `SSL_CERT_FILE` environment variable points to a missing file. Unset it, or point it at `certifi.where()`.

---

## Data use and model availability

MIMIC-CXR is credentialed data under the [PhysioNet Credentialed Health Data License](https://physionet.org/content/mimic-cxr-jpg/view-license/2.1.0/), which prohibits sharing the data with anyone else. Accordingly:
- **No images, reports, patient-level CSVs or generated reports are included in this repository.**
- **Trained weights are not distributed.** The report generator was trained on MIMIC report text and could reproduce parts of it, so its checkpoints are treated as restricted derivatives. Anyone with PhysioNet access can retrain them using this code.
- **The demo is intended to run locally** and should not be hosted publicly with the trained weights.

---

## References

- Johnson, A. E. W. et al. *MIMIC-CXR-JPG, a large publicly available database of labeled chest radiographs.* arXiv:1901.07042 (2019).
- Johnson, A. E. W. et al. *MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports.* Scientific Data 6, 317 (2019).
- Goldberger, A. L. et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23) (2000).
- Irvin, J. et al. *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison.* AAAI (2019).
- He, K. et al. *Deep Residual Learning for Image Recognition.* CVPR (2016).
- Alsentzer, E. et al. *Publicly Available Clinical BERT Embeddings.* Clinical NLP Workshop (2019).
- Selvaraju, R. R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV (2017).
- Smit, A. et al. *CheXbert: Combining Automatic Labelers and Expert Annotations for Accurate Radiology Report Labeling Using BERT.* EMNLP (2020).
- Papineni, K. et al. *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL (2002).
- Lin, C.-Y. *ROUGE: A Package for Automatic Evaluation of Summaries.* ACL Workshop (2004).
- Vedantam, R. et al. *CIDEr: Consensus-based Image Description Evaluation.* CVPR (2015).
- Chen, Z. et al. *Generating Radiology Reports via Memory-driven Transformer (R2Gen).* EMNLP (2020).
- Jin, H. et al. *PromptMRG: Diagnosis-Driven Prompts for Medical Report Generation.* AAAI (2024).
- Pérez-García, F. et al. *Exploring Scalable Medical Image Encoders Beyond Text Supervision (RAD-DINO).* arXiv:2401.10815 (2024).

---

**Author:** Omer Raza, MSc Data Science, NMIMS (NSoMASA), Mumbai
