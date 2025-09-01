# test_eval.py

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
from MSDS24036_03_Task1 import CNNtoRNN, Vocabulary, START_TOKEN, END_TOKEN, MAX_LEN

# Load vocabulary
def load_vocab(vocab_path="vocab.pth"):
    return torch.load(vocab_path, weights_only=False)

# Load and transform image
def load_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)

# Decode token indices to caption
def decode_caption(indices, vocab):
    words = []
    for idx in indices:
        word = vocab.itos.get(idx, "")
        if word in {"<pad>", "<start>", "<end>", "<unk>"}:
            continue
        words.append(word)
    return words

# Generate caption for a single image
def generate_caption(model, image_tensor, vocab, device):
    model.eval()
    with torch.no_grad():
        features = model.encoder(image_tensor.to(device))
        features = features.unsqueeze(1)
        hidden_states = None
        output_caption = [vocab.stoi[START_TOKEN]]

        for _ in range(MAX_LEN):
            last_token = torch.tensor([output_caption[-1]]).to(device)  # [1]
            embedding = model.decoder.embed(last_token).unsqueeze(1)    # [1, 1, embed_size]
                
            lstm_input = embedding if len(output_caption) > 1 else features
            hiddens, hidden_states = model.decoder.lstm(lstm_input, hidden_states)
            output = model.decoder.fc(hiddens.squeeze(1))               # [1, vocab_size]
            next_token = output.argmax(1).item()
                #print(f"Step {_}: next_token = {next_token}, word = {dataset.vocab.itos[next_token]}")

            if next_token == vocab.stoi[END_TOKEN]:
                break
            output_caption.append(next_token)

    return decode_caption(output_caption, vocab)

# Main
def main():
    # ✅ Provide image paths here
    image_paths = [
        "C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 3/Task1/Task_01_dataset_flicker/Images/10815824_2997e03d76.jpg"
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model and vocab
    vocab = load_vocab("C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 3/Task1/model/vocab.pth")
    model = CNNtoRNN(embed_size=256, hidden_size=512, vocab_size=len(vocab), num_layers=1).to(device)
    model.load_state_dict(torch.load("C:/Users/gg/Documents/MS Data Science/Semester 2/Deep Learning/Assignment 3/Task1/model/best_caption_model.pth", map_location=device))

    for image_path in image_paths:
        if not os.path.isfile(image_path):
            print(f"File not found: {image_path}")
            continue

        image_tensor = load_image(image_path)
        caption = generate_caption(model, image_tensor, vocab, device)
        caption_text = " ".join(caption)

        print(f"\nImage: {image_path}")
        print(f"Predicted Caption: {caption_text}")

        img = Image.open(image_path)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Caption: {caption_text}")
        plt.show()

if __name__ == "__main__":
    main()
