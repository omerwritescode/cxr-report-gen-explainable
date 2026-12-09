import os

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


def build_image_path(img_dir, subject_id, study_id, dicom_id):
    subj = f"p{str(subject_id)[:2]}/p{subject_id}"
    study = f"s{study_id}"
    return os.path.join(img_dir, "files", subj, study, f"{dicom_id}.jpg")


class CXRReportDataset(Dataset):
    def __init__(self, csv_path, img_dir, tokenizer, transform, max_length=128):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = build_image_path(self.img_dir, row["subject_id"], row["study_id"], row["dicom_id"])
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)

        encoding = self.tokenizer(
            row["findings"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return img, input_ids, attention_mask, labels
