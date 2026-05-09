"""
╔══════════════════════════════════════════════════════════════════╗
║  SignSense – Step 2: Train the Model                            ║
║                                                                  ║
║  Reads from:  training/dataset/raw/*.npy                        ║
║  Saves to:    training/export/                                   ║
║                                                                  ║
║  Run:  python train_model.py                                     ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, json
import numpy as np

# ── Paths (always relative to this script) ────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, 'dataset', 'raw')
EXPORT_DIR  = os.path.join(SCRIPT_DIR, 'export')
os.makedirs(EXPORT_DIR, exist_ok=True)

os.environ['TF_CPP_MIN_LOG_LEVEL']  = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import LabelEncoder
from sklearn.metrics         import classification_report, confusion_matrix
import seaborn as sns

# ── Config ────────────────────────────────────────────────────────────────────
EPOCHS        = 60
BATCH_SIZE    = 32
LEARNING_RATE = 0.001
DROPOUT       = 0.3
SEED          = 42

def load_dataset():
    X, y = [], []
    if not os.path.exists(DATASET_DIR):
        raise FileNotFoundError(
            f'\nDataset not found: {DATASET_DIR}'
            f'\nRun collect_data.py first!'
        )
    npy_files = sorted([f for f in os.listdir(DATASET_DIR) if f.endswith('.npy')])
    if not npy_files:
        raise FileNotFoundError(
            f'\nNo .npy files in: {DATASET_DIR}'
            f'\nRun collect_data.py first!'
        )
    print('\n── Loading dataset ─────────────────────────────────')
    for fname in npy_files:
        label   = fname.replace('.npy', '')
        samples = np.load(os.path.join(DATASET_DIR, fname))
        X.append(samples)
        y.extend([label] * len(samples))
        print(f'  {label:10s}: {len(samples):4d} samples')
    X = np.vstack(X).astype(np.float32)
    y = np.array(y)
    print(f'\n  Total  : {len(X)} samples')
    print(f'  Classes: {len(set(y))}')
    return X, y

def build_model(input_dim, num_classes):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, use_bias=False),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(DROPOUT),
        keras.layers.Dense(64, use_bias=False),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(DROPOUT / 2),
        keras.layers.Dense(num_classes, activation='softmax')
    ], name='SignSense_ASL')
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def plot_history(history, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history['accuracy'],     label='Train')
    ax1.plot(history.history['val_accuracy'], label='Val')
    ax1.set_title('Accuracy'); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(history.history['loss'],     label='Train')
    ax2.plot(history.history['val_loss'], label='Val')
    ax2.set_title('Loss'); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.suptitle('SignSense – Training', fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'  Plot saved   → {path}')

def plot_confusion(y_true, y_pred, classes, path):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title('Confusion Matrix – SignSense')
    plt.tight_layout()
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'  Confusion   → {path}')

def train():
    print('\n══════════════════════════════════════════════════')
    print('       SignSense – Model Training Pipeline')
    print('══════════════════════════════════════════════════')
    print(f'  Dataset : {DATASET_DIR}')
    print(f'  Export  : {EXPORT_DIR}')

    X, y_str = load_dataset()

    le      = LabelEncoder()
    y       = le.fit_transform(y_str)
    classes = list(le.classes_)
    N       = len(classes)
    print(f'\n  Classes ({N}): {classes}')

    labels_path = os.path.join(EXPORT_DIR, 'labels.json')
    with open(labels_path, 'w') as f:
        json.dump(classes, f, indent=2)
    print(f'  Labels saved → {labels_path}')

    X_tv,  X_test,  y_tv,  y_test  = train_test_split(
        X, y, test_size=0.10, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val  = train_test_split(
        X_tv, y_tv, test_size=0.15/0.90, random_state=SEED, stratify=y_tv)

    print(f'\n  Train : {len(X_train)}  |  Val : {len(X_val)}  |  Test : {len(X_test)}')

    model = build_model(63, N)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=10,
            restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=5, min_lr=1e-5, verbose=1),
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(EXPORT_DIR, 'best_model.h5'),
            monitor='val_accuracy', save_best_only=True, verbose=0)
    ]

    print('\n── Training ──────────────────────────────────────────')
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=callbacks, verbose=1
    )

    print('\n── Evaluation ────────────────────────────────────────')
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f'\n  ✅  Test Accuracy : {acc*100:.2f}%')
    print(f'      Test Loss     : {loss:.4f}')

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    report = classification_report(y_test, y_pred, target_names=classes)
    print('\n' + report)

    with open(os.path.join(EXPORT_DIR, 'report.txt'), 'w') as f:
        f.write(f'Test Accuracy: {acc*100:.2f}%\n\n{report}')

    plot_history(history,  os.path.join(EXPORT_DIR, 'training_plot.png'))
    plot_confusion(y_test, y_pred, classes, os.path.join(EXPORT_DIR, 'confusion.png'))

    model_path = os.path.join(EXPORT_DIR, 'model.h5')
    model.save(model_path)
    print(f'  Model saved  → {model_path}')

    print(f'\n  ✅  Training complete!  Accuracy: {acc*100:.2f}%')
    print('  Next: run  python export_weights.py\n')

if __name__ == '__main__':
    train()
