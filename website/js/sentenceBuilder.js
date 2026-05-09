/**
 * sentenceBuilder.js — Smoothing, duplicate prevention, word/sentence state
 */

import { isCommand, applyCommand } from './commands.js';

const SMOOTH_WINDOW          = 8;
const SAME_LABEL_COOLDOWN_MS = 2000;
const INPUT_COOLDOWN_MS      = 800;

function majority(arr) {
  if (!arr || !arr.length) return null;
  const freq = {};
  let best = null, bestCount = 0;
  for (const item of arr) {
    if (!item) continue;
    freq[item] = (freq[item] || 0) + 1;
    if (freq[item] > bestCount) { bestCount = freq[item]; best = item; }
  }
  return best;
}

export class SentenceBuilder {
  constructor(speakFn) {
    this.speakFn            = speakFn;
    this._window            = [];
    this.currentWord        = '';
    this.sentence           = '';
    this._lastAcceptTime    = 0;
    this._lastAcceptedLabel = null;
  }

  push(label) {
    const now = Date.now();
    this._window.push(label);
    if (this._window.length > SMOOTH_WINDOW) this._window.shift();
    if (this._window.length < SMOOTH_WINDOW) return false;

    const voted = majority(this._window);
    if (!voted) return false;
    if (now - this._lastAcceptTime < INPUT_COOLDOWN_MS) return false;
    if (voted === this._lastAcceptedLabel &&
        now - this._lastAcceptTime < SAME_LABEL_COOLDOWN_MS) return false;

    this._lastAcceptTime    = now;
    this._lastAcceptedLabel = voted;
    this._window            = [];

    if (isCommand(voted)) {
      const updated = applyCommand(voted,
        { currentWord: this.currentWord, sentence: this.sentence },
        this.speakFn);
      this.currentWord = updated.currentWord;
      this.sentence    = updated.sentence;
    } else {
      this.currentWord += voted;
    }
    return true;
  }

  getState() { return { currentWord: this.currentWord, sentence: this.sentence }; }

  reset() {
    this.currentWord = ''; this.sentence = '';
    this._window = []; this._lastAcceptTime = 0; this._lastAcceptedLabel = null;
  }
}
