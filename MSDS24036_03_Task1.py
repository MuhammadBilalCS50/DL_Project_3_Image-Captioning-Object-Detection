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


# MODEL
class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        for param in resnet.parameters():
            param.requires_grad = False
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        self.fc = nn.Linear(resnet.fc.in_features, embed_size)

    def forward(self, images):
        features = self.resnet(images)
        features = features.view(features.size(0), -1)
        features = self.fc(features)
        return features


class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        embeddings = self.embed(captions)
        features = features.unsqueeze(1)
        embeddings = torch.cat((features, embeddings), dim=1)
        hiddens, _ = self.lstm(embeddings)
        outputs = self.fc(hiddens)
        return outputs


class CNNtoRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super().__init__()
        self.encoder = EncoderCNN(embed_size)
        self.decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers)

    def forward(self, images, captions):
        features = self.encoder(images)
        outputs = self.decoder(features, captions)
        return outputs


# TRANSFORMS
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# TRAINING FUNCTION
class EarlyStopping:
    def __init__(self, patience=3):
        self.patience = patience
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None or val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


def decode_caption(tokens, vocab):
    words = []
    for token in tokens:
        word = vocab.itos.get(token, "<unk>")
        if word in ["<pad>", START_TOKEN, END_TOKEN]:
            continue
        words.append(word)
    return words


def train_model():
    dataset = FlickrDataset(DATA_DIR, CAPTION_FILE, transform=transform)
    pad_idx = dataset.vocab.stoi["<pad>"]

    # Data splitting
    total_size = len(dataset)
    indices = list(range(total_size))
    train_idx, test_val_idx = train_test_split(indices, train_size=1200, random_state=42)
    val_idx, test_idx = train_test_split(test_val_idx, test_size=200, random_state=42)

    train_data = Subset(dataset, train_idx)
    val_data = Subset(dataset, val_idx)
    test_data = Subset(dataset, test_idx)

    train_loader = DataLoader(dataset=train_data, batch_size=32, shuffle=True, collate_fn=MyCollate(pad_idx=pad_idx))
    val_loader = DataLoader(dataset=val_data, batch_size=32, shuffle=False, collate_fn=MyCollate(pad_idx=pad_idx))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNtoRNN(embed_size=256, hidden_size=512, vocab_size=len(dataset.vocab), num_layers=1).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5, verbose=True)
    early_stopping = EarlyStopping(patience=4)

    best_val_loss = float('inf')
    train_losses, val_losses = [], []
    train_bleu, val_bleu = [], []

    for epoch in range(1,21):
        model.train()
        total_loss = 0
        train_references, train_hypotheses = [], []
        for imgs, captions in train_loader:
            imgs, captions = imgs.to(device), captions.to(device)
            outputs = model(imgs, captions[:, :-1])
            loss = criterion(outputs[:, 1:].reshape(-1, outputs.shape[2]), captions[:, 1:].reshape(-1))

            predicted = outputs.argmax(2)
            for i in range(predicted.shape[1]):
                ref = captions[:, i].tolist()
                hyp = predicted[:, i].tolist()
                train_references.append([ref])
                train_hypotheses.append(hyp)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss) 


        # Validation
        model.eval()
        val_loss = 0
        val_references, val_hypotheses = [], []
        with torch.no_grad():
            for imgs, captions in val_loader:
                imgs, captions = imgs.to(device), captions.to(device)
                outputs = model(imgs, captions[:, :-1])
                loss = criterion(outputs[:, 1:].reshape(-1, outputs.shape[2]), captions[:, 1:].reshape(-1))
                val_loss += loss.item()

                predicted = outputs.argmax(2)
                for i in range(predicted.shape[1]):
                    ref = captions[:, i].tolist()
                    hyp = predicted[:, i].tolist()
                    val_references.append([ref])
                    val_hypotheses.append(hyp)

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        val_bleu_score = corpus_bleu(val_references, val_hypotheses)
        train_bleu_score = corpus_bleu(train_references, train_hypotheses)
        train_bleu.append(train_bleu_score)  # placeholder if needed later
        val_bleu.append(val_bleu_score)

        print(f"Epoch {epoch}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Train BLEU: {train_bleu_score:.4f}, Val BLEU: {val_bleu_score:.4f}")

        # Callbacks
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 3/Task1/model/best_caption_model.pth")

        scheduler.step(avg_val_loss)
        early_stopping(avg_val_loss)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break


    return model, val_data, test_data, train_losses, val_losses, train_bleu, val_bleu
    




if __name__ == '__main__':

    model, val_data, test_data, train_losses, val_losses, train_bleu, val_bleu = train_model()

    dataset = FlickrDataset(DATA_DIR, CAPTION_FILE, transform=transform)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Visualization
    plt.figure() 
    plt.plot(train_losses, label="Train Loss") 
    plt.plot(val_losses, label="Validation Loss") 
    plt.xlabel("Epoch") 
    plt.ylabel("Loss") 
    plt.title("Training and Validation Loss Curve") 
    plt.legend() 
    plt.savefig("C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 3/Task1/graphs/loss_curve.png")

    plt.figure() 
    plt.plot(train_bleu, label="Train BLEU")
    plt.plot(val_bleu, label="Val BLEU")
    plt.xlabel("Epoch")
    plt.ylabel("BLEU Score")
    plt.title("BLEU Score Over Epochs")
    plt.legend()
    plt.savefig("C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 3/Task1/graphs/bleu_score_plot.png")


    # Visualization: Show predicted vs actual captions on validation images
    model.eval()
    num_samples = 15  # how many samples to visualize
    fig, axs = plt.subplots(num_samples, 1, figsize=(10, 5 * num_samples))

    for i in range(num_samples):
        image, true_caption_tensor = val_data[i]
        image_input = image.unsqueeze(0).to(device)
        true_caption_tokens = true_caption_tensor.tolist()

        with torch.no_grad():
            features = model.encoder(image_input)              # features: [1, embed_size]
            features = features.unsqueeze(1)                   # [1, 1, embed_size] to match LSTM input
            hidden_states = None
            output_caption = [dataset.vocab.stoi[START_TOKEN]]

            for _ in range(MAX_LEN):
                last_token = torch.tensor([output_caption[-1]]).to(device)  # [1]
                embedding = model.decoder.embed(last_token).unsqueeze(1)    # [1, 1, embed_size]
                
                lstm_input = embedding if len(output_caption) > 1 else features
                hiddens, hidden_states = model.decoder.lstm(lstm_input, hidden_states)
                output = model.decoder.fc(hiddens.squeeze(1))               # [1, vocab_size]
                next_token = output.argmax(1).item()
                #print(f"Step {_}: next_token = {next_token}, word = {dataset.vocab.itos[next_token]}")

                if next_token == dataset.vocab.stoi[END_TOKEN]:
                    break
                output_caption.append(next_token)


        pred_text = " ".join(decode_caption(output_caption, dataset.vocab))
        true_text = " ".join(decode_caption(true_caption_tokens, dataset.vocab))

        # Denormalize and display image
        img_np = image.permute(1, 2, 0).numpy()
        img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_np = np.clip(img_np, 0, 1)

        axs[i].imshow(img_np)
        axs[i].axis('off')
        axs[i].set_title(f"Predicted: {pred_text}\nActual: {true_text}", fontsize=12)

    plt.tight_layout()
    plt.savefig("C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 3/Task1/graphs/predicted_vs_actual.png")


    torch.save(dataset.vocab, "C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 3/Task1/model/vocab.pth")

