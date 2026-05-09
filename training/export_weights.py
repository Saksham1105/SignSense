"""
╔══════════════════════════════════════════════════════════════════╗
║  SignSense – Step 3: Export Model to Website                    ║
║                                                                  ║
║  Reads:   training/export/model.h5 (or best_model.h5)           ║
║  Outputs: training/export/weights.json                           ║
║           training/export/labels.json                            ║
║                                                                  ║
║  Then AUTOMATICALLY copies both files to website/model/          ║
║                                                                  ║
║  Run:  python export_weights.py                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, json, shutil
import numpy as np

# ── Paths (always relative to this script) ────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR     = os.path.dirname(SCRIPT_DIR)           # SignSense_Complete/
EXPORT_DIR   = os.path.join(SCRIPT_DIR, 'export')
WEBSITE_MODEL= os.path.join(ROOT_DIR, 'website', 'model')

os.makedirs(EXPORT_DIR,    exist_ok=True)
os.makedirs(WEBSITE_MODEL, exist_ok=True)

os.environ['TF_CPP_MIN_LOG_LEVEL']  = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf

def find_model():
    for name in ['model.h5', 'model.keras', 'best_model.h5', 'best_model.keras']:
        p = os.path.join(EXPORT_DIR, name)
        if os.path.exists(p):
            return p
    return None

def export():
    print('\n══════════════════════════════════════════════════')
    print('       SignSense – Export Weights to Website')
    print('══════════════════════════════════════════════════')
    print(f'  Export dir  : {EXPORT_DIR}')
    print(f'  Website dir : {WEBSITE_MODEL}')

    model_path = find_model()
    if not model_path:
        raise FileNotFoundError(
            f'\nNo model found in: {EXPORT_DIR}'
            f'\nRun train_model.py first!'
        )
    print(f'\n  Loading: {os.path.basename(model_path)}')
    model = tf.keras.models.load_model(model_path)
    model.summary()

    layers_out = []

    for layer in model.layers:
        cfg     = layer.get_config()
        weights = layer.get_weights()
        ltype   = type(layer).__name__

        if ltype == 'Dense':
            W   = weights[0]
            b   = weights[1] if len(weights) > 1 else np.zeros(W.shape[1])
            act = cfg.get('activation', 'linear')
            if isinstance(act, dict):
                act = act.get('class_name', 'linear').lower()
            layers_out.append({
                'input':      int(W.shape[0]),
                'output':     int(W.shape[1]),
                'activation': act,
                'weights':    W.T.flatten().tolist(),
                'bias':       b.tolist()
            })
            print(f'  Dense      {W.shape[0]:4d} → {W.shape[1]:4d}  act={act}')

        elif ltype == 'BatchNormalization' and layers_out:
            gamma, beta, mean, var = weights
            eps   = cfg.get('epsilon', 1e-3)
            scale = gamma / np.sqrt(var + eps)
            shift = beta - mean * scale
            prev  = layers_out[-1]
            W_mat = np.array(prev['weights']).reshape(prev['output'], prev['input'])
            prev['weights'] = (W_mat * scale[:, None]).flatten().tolist()
            prev['bias']    = (np.array(prev['bias']) * scale + shift).tolist()
            print(f'  BatchNorm  folded into previous Dense')

        elif ltype == 'Activation' and layers_out:
            act_name = cfg.get('activation', 'linear')
            if isinstance(act_name, dict):
                act_name = act_name.get('class_name', 'linear').lower()
            layers_out[-1]['activation'] = act_name
            print(f'  Activation {act_name} → applied to previous Dense')

        elif ltype == 'Dropout':
            print(f'  Dropout    skipped')
        else:
            print(f'  {ltype}  skipped')

    # ── Verify activations ────────────────────────────────────────────────────
    print('\n  Final layer activations:')
    for i, l in enumerate(layers_out):
        print(f'    Layer {i}: {l["input"]:4d} → {l["output"]:4d}  activation={l["activation"]}')

    # ── Save weights.json ─────────────────────────────────────────────────────
    weights_path = os.path.join(EXPORT_DIR, 'weights.json')
    with open(weights_path, 'w') as f:
        json.dump({'layers': layers_out}, f)

    labels_path = os.path.join(EXPORT_DIR, 'labels.json')
    size_kb     = os.path.getsize(weights_path) / 1024
    total_params= sum(len(l['weights']) + len(l['bias']) for l in layers_out)

    print(f'\n  Parameters : {total_params:,}')
    print(f'  File size  : {size_kb:.1f} KB')
    print(f'  weights.json → {weights_path}')

    # ── Auto-copy to website/model/ ───────────────────────────────────────────
    shutil.copy(weights_path, os.path.join(WEBSITE_MODEL, 'weights.json'))
    shutil.copy(labels_path,  os.path.join(WEBSITE_MODEL, 'labels.json'))

    print(f'\n  ✅  Auto-copied to website/model/:')
    print(f'     {os.path.join(WEBSITE_MODEL, "weights.json")}')
    print(f'     {os.path.join(WEBSITE_MODEL, "labels.json")}')

    print('\n══════════════════════════════════════════════════')
    print('  ✅  Export complete!')
    print('══════════════════════════════════════════════════')
    print('\n  Your trained model is now live in the website.')
    print('  Run the website:  cd website && python -m http.server 8000')
    print('  Then open:        http://localhost:8000\n')

if __name__ == '__main__':
    export()
