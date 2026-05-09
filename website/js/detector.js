/**
 * detector.js — MediaPipe Hands wrapper (website version)
 * Uses window.location.origin for WASM file paths
 */

export class HandDetector {
  constructor() {
    this._hands           = null;
    this._latestLandmarks = null;
    this.ready            = false;
  }

  async init() {
    const HandsClass = await this._waitForHands(10000);
    if (!HandsClass) {
      throw new Error('MediaPipe failed to load. Make sure libs/ folder is complete.');
    }

    this._hands = new HandsClass({
  locateFile: (file) => {
    return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
  }
});

    this._hands.setOptions({
      maxNumHands:            1,
      modelComplexity:        1,
      minDetectionConfidence: 0.65,
      minTrackingConfidence:  0.55
    });

    this._hands.onResults((results) => {
      this._latestLandmarks =
        results.multiHandLandmarks?.length > 0
          ? results.multiHandLandmarks[0]
          : null;
    });

    await this._hands.initialize();
    this.ready = true;
    console.log('[SignSense] MediaPipe ready ✅');
  }

  _waitForHands(timeoutMs) {
    return new Promise((resolve) => {
      if (typeof window.Hands === 'function') return resolve(window.Hands);
      let elapsed = 0;
      const timer = setInterval(() => {
        elapsed += 200;
        if (typeof window.Hands === 'function') { clearInterval(timer); resolve(window.Hands); }
        else if (elapsed >= timeoutMs)           { clearInterval(timer); resolve(null); }
      }, 200);
    });
  }

  async sendFrame(videoEl) {
    if (this.ready && this._hands) await this._hands.send({ image: videoEl });
  }

  getLandmarks() { return this.ready ? this._latestLandmarks : null; }

  async close() {
    if (this._hands) { await this._hands.close(); this._hands = null; }
    this.ready = false;
  }
}
