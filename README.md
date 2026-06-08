# 👤 Face Age & Gender Prediction — ResNet50 + Scratch CNN

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)
![Lightning](https://img.shields.io/badge/PyTorch_Lightning-2.0-purple)
![Kaggle](https://img.shields.io/badge/Kaggle-Score_0.80-20BEFF)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Spaces-yellow)

A deep learning model that predicts both **age** (regression) and **gender** (classification) from facial images. Built as part of IIT Madras DL & GenAI course (Nov 2025).

🏆 **Kaggle Score: 0.80** (Harmonic Mean of F1 + nRMSE)  
📊 **TrackIO Dashboard:** https://saniaparveen-dlgenai-nppe.hf.space  
🤗 **HuggingFace Space:** https://huggingface.co/spaces/saniaparveen/dlgenai-nppe

---

## 🎯 Problem Statement

Given a face image, predict:
- **Age** — continuous value (regression)
- **Gender** — binary 0 or 1 (classification)

Evaluated using **Harmonic Mean of F1 Score and nRMSE** (higher is better).

---

## 📊 Results

| Model | Kaggle Score | Notes |
|-------|-------------|-------|
| Scratch CNN | Baseline | 4-layer CNN with BatchNorm |
| Fine-tuned ResNet50 | **0.80** | Frozen early layers, custom head |

---

## 🏗️ Model Architecture

### 1. Scratch CNN
- 3 Convolutional blocks (32 → 64 → 128 filters)
- BatchNormalization + MaxPooling after each block
- Dual output head: age (regression) + gender (classification)
- Trained from scratch on facial images

### 2. Fine-tuned ResNet50 ✅ Best Model
- Pretrained ResNet50 backbone (ImageNet weights)
- Early layers frozen to prevent overfitting
- Custom fully connected head for dual output
- Fine-tuned on 8,677 facial images

---

## 🛠️ Tech Stack

- **Framework:** PyTorch + PyTorch Lightning
- **Model:** ResNet50 (fine-tuned) + Custom CNN (from scratch)
- **Data Augmentation:** Random flip, rotation, color jitter
- **Experiment Tracking:** TrackIO
- **Platform:** Kaggle (training), HuggingFace Spaces (dashboard)

---

## 📁 Project Structure

```
face-age-gender-prediction/
├── notebook.ipynb       # Full training + inference notebook
├── requirements.txt     # Dependencies
└── README.md
```

---

## 🔧 Data Pipeline

```python
# Training transforms with augmentation
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])
```

---

## 🚀 Run Locally

```bash
git clone https://github.com/Saniaparveen0196/face-age-gender-prediction.git
cd face-age-gender-prediction
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

---

## 📈 Training Details

| Parameter | Scratch CNN | ResNet50 |
|-----------|-------------|----------|
| Optimizer | Adam | Adam |
| Learning Rate | 1e-3 | 1e-4 |
| Batch Size | 32 | 32 |
| Epochs | 10 | 15 |
| Input Size | 224×224 | 224×224 |

---

## 👩‍💻 Author

**Sania Parveen** — IIT Madras, B.S. Data Science  
🔗 [GitHub](https://github.com/Saniaparveen0196) | [HuggingFace](https://huggingface.co/saniaparveen) | [Kaggle](https://www.kaggle.com/Saniaparveen0196)
