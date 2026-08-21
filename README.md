# 🤟 SignSense – Complete Package - V.1

Real-time ASL Fingerspelling to Text.  
Includes the **website** + the full **training pipeline** in one folder.

---

## 👨‍💻 Author

**Saksham Raj Singh Chauhan**  
Computer Science & Engineering — AI & ML  
GitHub: [@Saksham1105](https://github.com/Saksham1105)

---

## 📁 Folder Structure

```
SignSense_Website_TrainModel/
│
├── website/                    ← The web application
│   ├── index.html              ← Open this in browser
│   ├── style.css
│   ├── app.js
│   ├── js/                     ← All JS modules
│   ├── libs/                   ← MediaPipe files
│   └── model/
│       ├── weights.json        ← Trained model weights
│       └── labels.json         ← Class labels
│
├── training/                   ← Model training pipeline
│   ├── collect_data.py         ← Step 1: Record hand gestures
│   ├── train_model.py          ← Step 2: Train neural network
│   ├── export_weights.py       ← Step 3: Export to website
│   ├── requirements.txt        ← Python dependencies
│   ├── dataset/
│   │   └── raw/                ← .npy files saved here
│   └── export/                 ← Trained model saved here
│
└── README.md                   ← This file
```

---

## 🌐 Running the Website

### Step 1 — Download missing WASM file (one time only)
```bash
cd website
curl -L "https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1646424915/hands_solution_simd_wasm_bin.wasm" -o "libs/hands_solution_simd_wasm_bin.wasm"
```

### Step 2 — Start local server
```bash
cd website
python -m http.server 8000
```

### Step 3 — Open browser
Go to: **http://localhost:8000**

> ⚠️ You MUST use a local server — browsers block camera access on `file://` URLs.

---

## 🧠 Training a New Model

### Install Python dependencies (one time)
```bash
cd training
pip install -r requirements.txt
```

### Step 1 — Collect Data
```bash
python training/collect_data.py
```
- Webcam opens, shows each letter one by one
- Press **SPACE** to start recording 200 frames per letter
- Hold your ASL sign steady while it records
- Press **N** to skip, **Q** to quit
- Records: A-Z + SPACE + DELETE + NOTHING

> **NOTHING** = no gesture / relaxed hand. Very important for accuracy!

### Step 2 — Train
```bash
python training/train_model.py
```
- Trains for up to 60 epochs with early stopping
- Saves accuracy/loss plots and confusion matrix
- Expect **95–100% accuracy** with clean data
- Takes ~2–5 minutes

### Step 3 — Export to Website
```bash
python training/export_weights.py
```
- Converts model to `weights.json`
- **Automatically copies** both files to `website/model/`
- Refresh the website — your new model is live!

---

## 🎮 Using the Website

| Action | How |
|--------|-----|
| Type a letter | Show ASL sign to camera |
| Add space | Open flat palm (all 5 fingers) |
| Delete last | Thumbs up gesture |
| Speak sentence | Click 🔊 Speak button |
| Copy text | Click 📋 Copy |
| Clear all | Click 🗑 Clear |

---

## 📊 ASL Signs Supported

```
A B C D E F G H I K L M N O P Q R S T U V W X Y Z
SPACE  DELETE  NOTHING
```

---

## 🔧 Troubleshooting

| Problem | Fix |
|---------|-----|
| Camera not working | Allow camera permission in browser |
| MediaPipe not loading | Run the curl command to download the .wasm file |
| Model predicts wrong | Re-collect data for confused letters, retrain |
| `fetch` error on file:// | Use `python -m http.server 8000` not file:// |
| numpy conflict | `pip install numpy==1.24.3` then reinstall others |
