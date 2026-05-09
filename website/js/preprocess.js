/**
 * preprocess.js — Normalise 21 MediaPipe landmarks to Float32Array[63]
 */

export const FEATURE_LENGTH = 63;

export function preprocessLandmarks(landmarks) {
  if (!landmarks || landmarks.length !== 21) return new Float32Array(FEATURE_LENGTH);
  const wrist = landmarks[0];
  const translated = landmarks.map(lm => ({
    x: lm.x - wrist.x,
    y: lm.y - wrist.y,
    z: lm.z - wrist.z
  }));
  let maxAbs = 0;
  for (const lm of translated) {
    maxAbs = Math.max(maxAbs, Math.abs(lm.x), Math.abs(lm.y), Math.abs(lm.z));
  }
  const scale    = maxAbs > 0 ? maxAbs : 1;
  const features = new Float32Array(FEATURE_LENGTH);
  translated.forEach((lm, i) => {
    features[i * 3 + 0] = lm.x / scale;
    features[i * 3 + 1] = lm.y / scale;
    features[i * 3 + 2] = lm.z / scale;
  });
  return features;
}
