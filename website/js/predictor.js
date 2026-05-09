/**
 * predictor.js — Loads weights.json and runs inference
 * Website version: uses regular fetch() with relative paths
 */

import { NeuralNet }      from './inference.js';
import { FEATURE_LENGTH } from './preprocess.js';

const CONFIDENCE_THRESHOLD = 0.70;

class TrainedPredictor {
  constructor(net, labels) {
    this.net    = net;
    this.labels = labels;
  }
  predict(features) {
    const scores = this.net.predict(features);
    let bestIdx  = 0;
    for (let i = 1; i < scores.length; i++) {
      if (scores[i] > scores[bestIdx]) bestIdx = i;
    }
    const confidence = scores[bestIdx];
    if (confidence < CONFIDENCE_THRESHOLD) return { label: null, confidence };
    return { label: this.labels[bestIdx], confidence };
  }
}

export async function loadPredictor() {
  // Website uses relative paths — no chrome.runtime needed
  let labels;
  try {
    const res = await fetch('model/labels.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    labels = await res.json();
    console.log('[SignSense] Labels loaded:', labels.length);
  } catch (err) {
    throw new Error('Cannot load model/labels.json: ' + err.message);
  }

  try {
    const net = await NeuralNet.load('model/weights.json');
    // warm-up
    net.predict(new Float32Array(FEATURE_LENGTH));
    console.log('[SignSense] Trained model loaded ✅');
    return new TrainedPredictor(net, labels);
  } catch (err) {
    throw new Error('Cannot load model/weights.json: ' + err.message);
  }
}
