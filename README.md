
# 🖼️ Image Captioning with CNN + RNN (Flickr8k Dataset)

This project implements an end-to-end image captioning system using a pretrained CNN encoder (ResNet50) and an LSTM decoder to generate captions for images in the Flickr8k dataset.

---

## 📂 Project Structure

```
├── MSDS24036_03_Task1.py         # Main training and evaluation script
├── model/
│   └── best_caption_model.pth    # Saved best model weights
│   └── vocab.pth                 # Vocabulary object
├── graphs/
│   ├── loss_curve.png            # Training vs Validation Loss Plot
│   └── bleu_score_plot.png       # BLEU Score Plot
├── predicted_vs_actual.png       # Generated vs Actual captions
├── test_eval.py                  # Script to test model on custom images
├── requirements.txt              # Python dependencies
├── README.md                     # You're here
```

---

## 📦 Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

---

## 🧠 Model Overview

- **Encoder**: ResNet50 (pretrained on ImageNet) → Fully connected layer → 256-dim image embedding
- **Decoder**: Embedding layer → 1-layer LSTM → Linear → Vocabulary distribution
- **Loss**: CrossEntropyLoss (ignoring `<pad>`)
- **Optimizer**: Adam
- **Scheduler**: ReduceLROnPlateau
- **EarlyStopping**: Stops training if validation loss doesn’t improve

---

## 📊 Evaluation Metrics

- **BLEU Score**: Measures similarity between generated and reference captions.
- **Loss Curves**: Track training and validation convergence.

---

## 🏃‍♂️ Running the Code

### 🔹 Train the model
```bash
python MSDS24036_03_Task1.py
```

### 🔹 Evaluate on custom images
Edit image paths in `test_eval.py`, then run:

```bash
python test_eval.py
```

---

## 📈 Results

- Final **Validation BLEU Score**: ~0.186
- Model shows consistent improvement but limited by training set size.
- Predictions are generic; can be improved using beam search and attention.

---

## 📌 Recommendations

- Use all ~6000 images for training
- Replace greedy decoding with beam search
- Use GloVe embeddings in the decoder
- Add attention mechanism
- Fine-tune CNN instead of freezing all layers

---

## 📷 Sample Output

![Predicted vs Actual Captions](graphs/predicted_vs_actual.png)

---

## 🧑‍💻 Author

Muhammad Bilal  
MSDS - Deep Learning Assignment 3  
