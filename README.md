# 🎬 Telugu Box Office Revenue Predictor

A Deep Learning web app that predicts the worldwide box office collection (₹ Crores) of Telugu movies — built from scratch using NumPy and deployed via Streamlit.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?style=flat-square&logo=streamlit)
![NumPy](https://img.shields.io/badge/NumPy-DL%20from%20scratch-013243?style=flat-square&logo=numpy)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 📸 Features

- 🧠 **Custom Deep Neural Network** — fully implemented in NumPy (no TensorFlow/PyTorch)
- 🎯 **Revenue Prediction** — predicts worldwide collection in ₹ Crores
- 🏆 **Verdict Classification** — Blockbuster / Hit / Average / Below Average / Flop
- 📉 **Live Training Loss Curve** — rendered in the app on every session
- 🎞️ **Comparable Movies** — shows the 5 most similar box office results from the dataset
- 📊 **Dataset Dashboard** — top 10 grossing movies, KPIs, and dataset stats

---

## 🏗️ Model Architecture

```
Input (9 features)
    │
    ▼
Dense(128, ReLU)
    │
Dropout(30%)
    │
Dense(64, ReLU)
    │
Dropout(20%)
    │
Dense(32, LeakyReLU)
    │
Dense(1, Linear)  ──► Predicted Collection (₹ Cr)
```

| Component       | Detail                                      |
|----------------|---------------------------------------------|
| Optimizer       | Adam (β1=0.9, β2=0.999) + Weight Decay     |
| Loss Function   | Huber Loss (δ=1, robust to mega-hits)       |
| Regularization  | Dropout + Early Stopping (patience=80)      |
| LR Schedule     | Step decay ×0.5 every 150 epochs            |
| Weight Init     | He initialization                           |

---

## 📥 Input Features

| Feature            | Type        | Description                          |
|-------------------|-------------|--------------------------------------|
| `hero`             | Categorical | Lead actor (31 unique heroes)        |
| `director`         | Categorical | Director (55 unique directors)       |
| `budget_crores`    | Numeric     | Production budget in ₹ Crores        |
| `screens`          | Numeric     | Number of screens at release         |
| `genre`            | Categorical | Movie genre (31 unique genres)       |
| `release_season`   | Categorical | Summer / Sankranti / Dussehra / etc. |
| `is_sequel`        | Binary      | Whether the movie is a sequel        |
| `has_big_music`    | Binary      | Whether it has a hit music album     |
| `year`             | Numeric     | Release year                         |

**Target:** `worldwide_collection_crores` (continuous regression)

---

## 🚀 Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/your-username/telugu-boxoffice-predictor.git
cd telugu-boxoffice-predictor
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # macOS / Linux
venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## ☁️ Deploy to Streamlit Cloud (Free)

1. Push this repository to GitHub (all 3 files must be in the root)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo
4. Set **Main file path** → `app.py`
5. Click **Deploy** — your public URL is ready in ~2 minutes ✅

---

## 📁 Project Structure

```
telugu-boxoffice-predictor/
│
├── app.py                  # Main Streamlit app + DL model (NumPy)
├── telugu_movies.csv       # Dataset (88 Telugu movies, 2009–2024)
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── LICENSE                 # MIT License
└── .gitignore              # Files excluded from version control
```

---

## 📊 Dataset

- **88 Telugu movies** spanning 2009–2024
- Covers heroes like Prabhas, Allu Arjun, Mahesh Babu, Ram Charan, Jr NTR and more
- Collection range: ₹0 Cr (flop) to ₹1810 Cr (Baahubali 2)
- Source: Manually curated from publicly available box office records

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 🙌 Acknowledgements

- Telugu film industry box office data from public records
- Streamlit for the rapid web deployment framework
- Inspired by the incredible run of Telugu cinema in the 2010s–2020s 🎥
