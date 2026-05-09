/**
 * inference.js — Pure JS neural network (no TF.js, no eval)
 */

function relu(arr) {
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = arr[i] > 0 ? arr[i] : 0;
  return out;
}

function softmax(arr) {
  const out = new Float32Array(arr.length);
  let max = arr[0];
  for (let i = 1; i < arr.length; i++) if (arr[i] > max) max = arr[i];
  let sum = 0;
  for (let i = 0; i < arr.length; i++) { out[i] = Math.exp(arr[i] - max); sum += out[i]; }
  for (let i = 0; i < arr.length; i++) out[i] /= sum;
  return out;
}

function denseLayer(x, weights, bias, activation) {
  const inputSize  = x.length;
  const outputSize = bias.length;
  const out        = new Float32Array(outputSize);
  for (let o = 0; o < outputSize; o++) {
    let sum = bias[o];
    const offset = o * inputSize;
    for (let i = 0; i < inputSize; i++) sum += weights[offset + i] * x[i];
    out[o] = sum;
  }
  if (activation === 'relu')    return relu(out);
  if (activation === 'softmax') return softmax(out);
  return out;
}

export class NeuralNet {
  constructor(layerDefs) {
    this.layers = layerDefs.map(l => ({
      weights:    new Float32Array(l.weights),
      bias:       new Float32Array(l.bias),
      activation: l.activation,
    }));
  }

  predict(input) {
    let x = input;
    for (const layer of this.layers) {
      x = denseLayer(x, layer.weights, layer.bias, layer.activation);
    }
    return x;
  }

  static async load(url) {
    const res  = await fetch(url);
    if (!res.ok) throw new Error(`Cannot load model: ${res.status}`);
    const data = await res.json();
    return new NeuralNet(data.layers);
  }
}
