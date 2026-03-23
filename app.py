import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ─────────────────────────────────────────────
# 1.  Deep Learning Model (NumPy from scratch)
# ─────────────────────────────────────────────

class DenseLayer:
    def __init__(self, in_dim, out_dim, activation='relu'):
        scale = np.sqrt(2.0 / in_dim)
        self.W = np.random.randn(in_dim, out_dim) * scale
        self.b = np.zeros((1, out_dim))
        self.activation = activation
        self.x = None
        self.z = None

    def forward(self, x):
        self.x = x
        self.z = x @ self.W + self.b
        if self.activation == 'relu':
            return np.maximum(0, self.z)
        elif self.activation == 'leaky_relu':
            return np.where(self.z > 0, self.z, 0.01 * self.z)
        return self.z  # linear

    def backward(self, grad_out, lr):
        if self.activation == 'relu':
            grad_z = grad_out * (self.z > 0)
        elif self.activation == 'leaky_relu':
            grad_z = grad_out * np.where(self.z > 0, 1.0, 0.01)
        else:
            grad_z = grad_out
        grad_W = self.x.T @ grad_z
        grad_b = grad_z.sum(axis=0, keepdims=True)
        grad_x = grad_z @ self.W.T
        self.W -= lr * grad_W
        self.b -= lr * grad_b
        return grad_x


class DropoutLayer:
    def __init__(self, rate=0.3):
        self.rate = rate
        self.mask = None

    def forward(self, x, training=True):
        if training:
            self.mask = (np.random.rand(*x.shape) > self.rate) / (1 - self.rate)
            return x * self.mask
        return x

    def backward(self, grad_out, lr=None):
        return grad_out * self.mask


class BoxOfficeNet:
    """
    Architecture:
      Input(9) → Dense(128,relu) → Dropout(0.3)
               → Dense(64,relu)  → Dropout(0.2)
               → Dense(32,leaky_relu)
               → Dense(1, linear)
    Loss: Huber (δ=1) – robust to outliers like Baahubali 2
    Optimizer: Adam with weight-decay
    """

    def __init__(self, input_dim=9):
        self.layers = [
            DenseLayer(input_dim, 128, 'relu'),
            DropoutLayer(0.3),
            DenseLayer(128, 64, 'relu'),
            DropoutLayer(0.2),
            DenseLayer(64, 32, 'leaky_relu'),
            DenseLayer(32, 1, 'linear'),
        ]
        # Adam state
        self._init_adam()
        self.train_losses = []
        self.val_losses   = []

    def _init_adam(self):
        self.t = 0
        self.adam = []
        for l in self.layers:
            if isinstance(l, DenseLayer):
                self.adam.append({'mW': np.zeros_like(l.W), 'vW': np.zeros_like(l.W),
                                   'mb': np.zeros_like(l.b), 'vb': np.zeros_like(l.b)})

    def forward(self, x, training=True):
        for l in self.layers:
            if isinstance(l, DropoutLayer):
                x = l.forward(x, training)
            else:
                x = l.forward(x)
        return x

    def _huber_loss(self, y_pred, y_true, delta=1.0):
        r = y_pred.flatten() - y_true
        return np.where(np.abs(r) <= delta,
                        0.5 * r**2,
                        delta * (np.abs(r) - 0.5 * delta)).mean()

    def _huber_grad(self, y_pred, y_true, delta=1.0):
        r = y_pred.flatten() - y_true
        g = np.where(np.abs(r) <= delta, r, delta * np.sign(r))
        return g.reshape(-1, 1) / len(y_true)

    def backward(self, y_pred, y_true, lr=1e-3, wd=1e-4):
        grad = self._huber_grad(y_pred, y_true)
        adam_idx = len(self.adam) - 1
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8

        for l in reversed(self.layers):
            if isinstance(l, DropoutLayer):
                grad = l.backward(grad)
            else:
                # compute raw gradients manually for Adam
                if l.activation == 'relu':
                    gz = grad * (l.z > 0)
                elif l.activation == 'leaky_relu':
                    gz = grad * np.where(l.z > 0, 1.0, 0.01)
                else:
                    gz = grad

                gW = l.x.T @ gz + wd * l.W
                gb = gz.sum(axis=0, keepdims=True)
                grad = gz @ l.W.T

                a = self.adam[adam_idx]
                a['mW'] = b1*a['mW'] + (1-b1)*gW
                a['vW'] = b2*a['vW'] + (1-b2)*gW**2
                a['mb'] = b1*a['mb'] + (1-b1)*gb
                a['vb'] = b2*a['vb'] + (1-b2)*gb**2

                mW_h = a['mW'] / (1 - b1**self.t)
                vW_h = a['vW'] / (1 - b2**self.t)
                mb_h = a['mb'] / (1 - b1**self.t)
                vb_h = a['vb'] / (1 - b2**self.t)

                l.W -= lr * mW_h / (np.sqrt(vW_h) + eps)
                l.b -= lr * mb_h / (np.sqrt(vb_h) + eps)
                adam_idx -= 1

    def fit(self, X, y, epochs=600, lr=3e-3, batch_size=16,
            val_split=0.15, lr_decay=True, progress_cb=None):
        np.random.seed(42)
        n = len(X)
        val_n = max(1, int(n * val_split))
        idx = np.random.permutation(n)
        val_idx, tr_idx = idx[:val_n], idx[val_n:]
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        best_val, patience, counter = np.inf, 80, 0
        best_W = self._snapshot()

        for ep in range(1, epochs + 1):
            if lr_decay and ep % 150 == 0:
                lr *= 0.5
            perm = np.random.permutation(len(X_tr))
            X_tr, y_tr = X_tr[perm], y_tr[perm]
            for i in range(0, len(X_tr), batch_size):
                Xb = X_tr[i:i+batch_size]
                yb = y_tr[i:i+batch_size]
                pred = self.forward(Xb, training=True)
                self.backward(pred, yb, lr)

            tr_pred  = self.forward(X_tr, training=False)
            val_pred = self.forward(X_val, training=False)
            tl = self._huber_loss(tr_pred, y_tr)
            vl = self._huber_loss(val_pred, y_val)
            self.train_losses.append(tl)
            self.val_losses.append(vl)

            if vl < best_val:
                best_val = vl
                best_W = self._snapshot()
                counter = 0
            else:
                counter += 1
            if counter >= patience:
                self._restore(best_W)
                break

            if progress_cb and ep % 50 == 0:
                progress_cb(ep, epochs, tl, vl)

        self._restore(best_W)

    def predict(self, X):
        return self.forward(X, training=False).flatten()

    def _snapshot(self):
        return [(l.W.copy(), l.b.copy()) for l in self.layers if isinstance(l, DenseLayer)]

    def _restore(self, snap):
        i = 0
        for l in self.layers:
            if isinstance(l, DenseLayer):
                l.W, l.b = snap[i]
                i += 1


# ─────────────────────────────────────────────
# 2.  Data loading & preprocessing
# ─────────────────────────────────────────────

@st.cache_resource
def load_and_train():
    df = pd.read_csv('telugu_movies.csv')
    df['genre'] = df['genre'].fillna('Unknown')

    le_hero   = LabelEncoder()
    le_dir    = LabelEncoder()
    le_genre  = LabelEncoder()
    le_season = LabelEncoder()

    df['hero_enc']    = le_hero.fit_transform(df['hero'])
    df['director_enc']= le_dir.fit_transform(df['director'])
    df['genre_enc']   = le_genre.fit_transform(df['genre'])
    df['season_enc']  = le_season.fit_transform(df['release_season'])
    df['is_sequel_enc']    = (df['is_sequel']    == 'Yes').astype(int)
    df['has_big_music_enc']= (df['has_big_music']== 'Yes').astype(int)

    features = ['hero_enc','director_enc','budget_crores','screens',
                'genre_enc','season_enc','is_sequel_enc','has_big_music_enc','year']
    X = df[features].values.astype(float)
    y = df['worldwide_collection_crores'].values.astype(float)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_s = scaler_X.fit_transform(X)
    y_s = scaler_y.fit_transform(y.reshape(-1,1)).flatten()

    np.random.seed(42)
    model = BoxOfficeNet(input_dim=9)
    model.fit(X_s, y_s, epochs=600, lr=3e-3, batch_size=16)

    encoders = dict(hero=le_hero, director=le_dir,
                    genre=le_genre, season=le_season)
    return model, scaler_X, scaler_y, encoders, df


# ─────────────────────────────────────────────
# 3.  Streamlit UI
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Telugu Box Office Predictor",
    page_icon="🎬",
    layout="wide"
)

# ── CSS ──
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
  .hero-banner {
      background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
      border-radius: 16px; padding: 2rem 2.5rem; margin-bottom: 1.5rem;
      box-shadow: 0 8px 32px rgba(0,0,0,0.4);
  }
  .hero-banner h1 { color: #e94560; font-size: 2.2rem; margin:0; }
  .hero-banner p  { color: #a8b2d8; font-size: 1rem; margin: 0.4rem 0 0; }
  .metric-card {
      background: linear-gradient(135deg, #0f3460, #16213e);
      border: 1px solid #e94560; border-radius: 12px;
      padding: 1.2rem; text-align: center;
  }
  .metric-card .val { font-size: 2rem; font-weight: 700; color: #e94560; }
  .metric-card .lbl { font-size: 0.8rem; color: #a8b2d8; margin-top: 4px; }
  .verdict-badge {
      display: inline-block; border-radius: 20px; padding: 6px 22px;
      font-weight: 700; font-size: 1.1rem; margin-top: 8px;
  }
  .stButton>button {
      background: linear-gradient(90deg, #e94560, #c62a47);
      color: white; border: none; border-radius: 8px;
      font-size: 1rem; font-weight: 600; padding: 0.6rem 2rem;
      width: 100%; transition: 0.3s;
  }
  .stButton>button:hover { opacity: 0.88; transform: translateY(-1px); }
  .section-header { color: #e94560; font-size: 1.1rem; font-weight: 600;
                    border-bottom: 1px solid #e94560; padding-bottom: 4px; margin: 1rem 0 0.6rem; }
</style>
""", unsafe_allow_html=True)

# ── Banner ──
st.markdown("""
<div class="hero-banner">
  <h1>🎬 Telugu Box Office Revenue Predictor</h1>
  <p>Deep Learning model trained on 88 Telugu movies · Predicts Worldwide Collection (₹ Crores)</p>
</div>
""", unsafe_allow_html=True)

# ── Load / train (cached) ──
with st.spinner("🧠 Training Deep Learning model on Telugu Box Office data…"):
    model, scaler_X, scaler_y, encoders, df = load_and_train()

st.success("✅ Model ready! Fill in the details below and hit **Predict**.")

# ── Two-column layout ──
left, right = st.columns([1.1, 1], gap="large")

with left:
    st.markdown('<div class="section-header">🎭 Cast & Crew</div>', unsafe_allow_html=True)
    hero     = st.selectbox("Lead Actor (Hero)", sorted(encoders['hero'].classes_))
    director = st.selectbox("Director",          sorted(encoders['director'].classes_))
    genre    = st.selectbox("Genre",             sorted(encoders['genre'].classes_))

    st.markdown('<div class="section-header">📅 Release Details</div>', unsafe_allow_html=True)
    season = st.selectbox("Release Season", sorted(encoders['season'].classes_))
    year   = st.slider("Release Year", 2009, 2028, 2025)
    is_sequel     = st.radio("Is it a Sequel?",        ["No", "Yes"], horizontal=True)
    has_big_music = st.radio("Has Big Music Album?",   ["No", "Yes"], horizontal=True)

    st.markdown('<div class="section-header">💰 Production</div>', unsafe_allow_html=True)
    budget  = st.number_input("Budget (₹ Crores)", min_value=1,  max_value=500, value=50,  step=5)
    screens = st.number_input("Number of Screens", min_value=100, max_value=10000, value=1500, step=100)

    predict_btn = st.button("🎯 Predict Box Office Collection")

with right:
    st.markdown('<div class="section-header">📊 Dataset Overview</div>', unsafe_allow_html=True)

    # KPI cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="val">88</div><div class="lbl">Movies</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="val">₹{int(df["worldwide_collection_crores"].mean())}Cr</div><div class="lbl">Avg Collection</div></div>', unsafe_allow_html=True)
    with c3:
        top = df.loc[df['worldwide_collection_crores'].idxmax(), 'movie_name']
        st.markdown(f'<div class="metric-card"><div class="val">🏆</div><div class="lbl">{top}</div></div>', unsafe_allow_html=True)

    # Training loss curve
    st.markdown('<div class="section-header">📉 Training Loss Curve</div>', unsafe_allow_html=True)
    loss_df = pd.DataFrame({
        'Epoch':       list(range(1, len(model.train_losses)+1)),
        'Train Loss':  model.train_losses,
        'Val Loss':    model.val_losses,
    }).set_index('Epoch')
    st.line_chart(loss_df, color=['#e94560','#4ecdc4'])

    # Top 10 movies chart
    st.markdown('<div class="section-header">🏅 Top 10 Highest Grossing Movies</div>', unsafe_allow_html=True)
    top10 = df.nlargest(10, 'worldwide_collection_crores')[['movie_name','worldwide_collection_crores']].set_index('movie_name')
    st.bar_chart(top10)

# ── Prediction output ──
if predict_btn:
    hero_enc   = encoders['hero'].transform([hero])[0]
    dir_enc    = encoders['director'].transform([director])[0]
    genre_enc  = encoders['genre'].transform([genre])[0]
    season_enc = encoders['season'].transform([season])[0]
    is_seq_enc = 1 if is_sequel == 'Yes' else 0
    music_enc  = 1 if has_big_music == 'Yes' else 0

    X_input = np.array([[hero_enc, dir_enc, budget, screens,
                          genre_enc, season_enc, is_seq_enc, music_enc, year]])
    X_scaled = scaler_X.transform(X_input)
    y_pred_s = model.predict(X_scaled)
    y_pred   = scaler_y.inverse_transform(y_pred_s.reshape(-1,1)).flatten()[0]
    y_pred   = max(0, y_pred)

    # ROI
    roi = ((y_pred - budget) / budget) * 100

    # Verdict
    if y_pred >= 250:    verdict, color, emoji = "BLOCKBUSTER 🔥", "#00d4aa", "🔥"
    elif y_pred >= 100:  verdict, color, emoji = "HIT ✅",          "#4ecdc4", "✅"
    elif y_pred >= 60:   verdict, color, emoji = "AVERAGE 🟡",      "#ffd166", "🟡"
    elif y_pred >= 30:   verdict, color, emoji = "BELOW AVERAGE ⚠️","#f4a261", "⚠️"
    else:                verdict, color, emoji = "FLOP 💀",          "#e94560", "💀"

    st.markdown("---")
    st.markdown("### 🎯 Prediction Results")

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:#e94560">₹{y_pred:.1f}Cr</div><div class="lbl">Predicted Collection</div></div>', unsafe_allow_html=True)
    with r2:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:#4ecdc4">₹{budget}Cr</div><div class="lbl">Budget</div></div>', unsafe_allow_html=True)
    with r3:
        roi_color = "#00d4aa" if roi > 0 else "#e94560"
        st.markdown(f'<div class="metric-card"><div class="val" style="color:{roi_color}">{roi:.0f}%</div><div class="lbl">Est. ROI</div></div>', unsafe_allow_html=True)
    with r4:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:{color}">{emoji}</div><div class="lbl">{verdict}</div></div>', unsafe_allow_html=True)

    # Comparable movies
    st.markdown("#### 🎞️ Similar Box Office Movies in Dataset")
    similar = df.copy()
    similar['diff'] = (similar['worldwide_collection_crores'] - y_pred).abs()
    comp = similar.nsmallest(5, 'diff')[['movie_name','hero','budget_crores','worldwide_collection_crores','verdict']]
    comp.columns = ['Movie','Hero','Budget (Cr)','Collection (Cr)','Verdict']
    st.dataframe(comp, use_container_width=True, hide_index=True)

# ── Footer ──
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#a8b2d8;font-size:0.8rem'>"
    "Built with a custom NumPy Deep Neural Network (9→128→64→32→1) · Adam Optimizer · Huber Loss · Early Stopping"
    "</p>", unsafe_allow_html=True
)
