import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
from sklearn.model_selection import train_test_split
import nltk
from collections import Counter
import json
from torch.optim.lr_scheduler import ReduceLROnPlateau

nltk.download('punkt')
nltk.download('punkt_tab')

# CONFIG
DATA_DIR = "C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 3/Task1/Task_01_dataset_flicker/Images"
CAPTION_FILE = "C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 3/Task1/Task_01_dataset_flicker/captions.txt"
MAX_LEN = 50
START_TOKEN = "<start>"
END_TOKEN = "<end>"

# TEXT PREPROCESSING
class Vocabulary:
    def __init__(self, freq_threshold):
        self.itos = {0: "<pad>", 1: START_TOKEN, 2: END_TOKEN, 3: "<unk>"}
        self.stoi = {v: k for k, v in self.itos.items()}
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    def tokenizer(self, text):
        return nltk.word_tokenize(text.lower())

    def build_vocab(self, sentence_list):
        frequencies = Counter()
        idx = 4

        for sentence in sentence_list:
            tokens = self.tokenizer(sentence)
            frequencies.update(tokens)

        for word, freq in frequencies.items():
            if freq >= self.freq_threshold:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1

    def numericalize(self, text):
        tokenized_text = self.tokenizer(text)
        return [self.stoi.get(token, self.stoi["<unk>"]) for token in tokenized_text]


# DATASET
class FlickrDataset(Dataset):
    def __init__(self, root_dir, captions_file, transform=None, freq_threshold=5):
        self.root_dir = root_dir
        self.transform = transform

        with open(captions_file, 'r') as f:
            lines = f.readlines()[1:]

        self.imgs = []
        self.captions = []

        for line in lines:
            line = line.strip()
            img_id, caption = line.split(',',1)
            img_id = img_id.split('#')[0]
            caption = f"{START_TOKEN} {caption} {END_TOKEN}"
            self.imgs.append(img_id)
            self.captions.append(caption)

        self.vocab = Vocabulary(freq_threshold)
        self.vocab.build_vocab(self.captions)

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, index):
        caption = self.captions[index]
        img_id = self.imgs[index]
        img_path = os.path.join(self.root_dir, img_id)

        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        numericalized_caption = [self.vocab.stoi[START_TOKEN]]
        numericalized_caption += self.vocab.numericalize(caption)
        numericalized_caption.append(self.vocab.stoi[END_TOKEN])

        return image, torch.tensor(numericalized_caption)


# COLLATE FUNCTION
class MyCollate:
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        images = [item[0] for item in batch]
        captions = [item[1] for item in batch]
        images = torch.stack(images)
        captions = nn.utils.rnn.pad_sequence(captions, batch_first=True, padding_value=self.pad_idx)
        return images, captions


