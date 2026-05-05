# FDCS-Net V4: AI vs Real Image Classifier

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange)

## 📖 Project Overview
FDCS-Net V4 is a production-grade, hybrid deep learning architecture designed to distinguish between real photographs and AI-generated images. By leveraging a multi-branch approach that analyzes spatial features, frequency-domain artifacts (FFT), and color stability, this model provides highly accurate and forensically transparent classifications.

## 🎯 Problem Statement
With the rapid advancement of generative AI (e.g., Midjourney, DALL-E, Stable Diffusion), distinguishing between real and synthetic media has become increasingly difficult. Traditional CNNs often struggle to generalize across different generative models. FDCS-Net V4 addresses this by moving beyond naive spatial analysis, incorporating multi-domain forensic cues (frequency artifacts and color perturbation stability) using an attention-based fusion mechanism.

## ✨ Features
- **Hybrid Multi-Branch Architecture**: Combines an EfficientNet-B0 spatial backbone with custom CNN branches for FFT magnitude and color stability.
- **Attention-Based Fusion**: Dynamically weighs the importance of spatial, frequency, and color features for each image.
- **Auxiliary Supervision**: Dedicated classifier heads for each branch during training to prevent branch collapse.
- **Three-Stage Training Pipeline**: Staged freezing and unfreezing of backbone networks to ensure robust feature extraction and prevent overfitting.
- **Forensic Transparency**: Capable of generating visual maps (GradCAM, FFT, Color Stability) to explain the model's decision-making process.

## 🛠️ Tech Stack
- **Language:** Python 3.9+
- **Deep Learning Framework:** TensorFlow & Keras
- **Data Processing:** NumPy, Pandas, Scikit-learn
- **Visualization:** Matplotlib

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Rishijain411/FDCS-Net.git
   cd FDCS-Net
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   # On Windows use:
   venv\Scripts\activate
   # On Mac/Linux use:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### 1. Data Preparation
Place your training and testing datasets in the `data/` directory following this structure:
```text
data/
├── train/
│   ├── real/
│   └── ai/
└── test/
    ├── real/
    └── ai/
```

### 2. Training the Model
Run the 3-stage training pipeline. You can adjust hyperparameters in `configs/config.py`.
```bash
python src/train.py
```
This will automatically save the trained weights and the final model to the `models/` directory.

### 3. Inference / Prediction
To classify a single image or an entire directory of images using the trained model:
```bash
# Predict a single image
python src/predict.py --model models/fdcsnet_v4_final.keras --image path/to/test_image.jpg

# Predict all images in a directory
python src/predict.py --model models/fdcsnet_v4_final.keras --dir path/to/images/
```

## 📊 Results

| Metric | Real Images | AI Images | Overall |
|--------|-------------|-----------|---------|
| **Precision** | 0.93 | 0.95 | **0.94** |
| **Recall**    | 0.96 | 0.91 | **0.94** |
| **F1-Score**  | 0.94 | 0.93 | **0.94** |

- **Optimal Threshold:** 0.8117
- **AUC-ROC:** 0.9748

*(Note: These are baseline results from the internal validation set. Your results may vary based on your specific dataset.)*

## 📂 Project Structure

```text
├── configs/
│   └── config.py              # Global configurations and hyperparameters
├── data/                      # Dataset folder (ignored in git)
├── models/                    # Saved models and weights (ignored in git)
├── notebooks/                 # Jupyter notebooks for EDA and experimentation
├── reports/                   # PDF reports, presentations, and documentation
├── src/
│   ├── data_preprocessing.py  # Data loading and augmentation pipelines
│   ├── model.py               # FDCS-Net V4 architecture definition
│   ├── train.py               # 3-stage training script
│   ├── predict.py             # CLI script for inference
│   └── utils.py               # Shared utility functions (metrics, plotting)
├── .gitignore
├── README.md
└── requirements.txt
```

## 👤 Author
**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your Profile](https://linkedin.com/in/yourprofile)

## 📝 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
