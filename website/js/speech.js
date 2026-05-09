/**
 * speech.js — Web Speech API wrapper
 */

export class Speech {
  constructor() {
    this._synth = window.speechSynthesis;
    this._voice = null;
    if (this._synth.onvoiceschanged !== undefined) {
      this._synth.onvoiceschanged = () => this._selectVoice();
    }
    this._selectVoice();
  }
  _selectVoice() {
    const voices = this._synth.getVoices();
    if (!voices.length) return;
    this._voice = voices.find(v => v.lang === 'en-US' && v.localService)
      || voices.find(v => v.lang.startsWith('en'))
      || voices[0];
  }
  speak(text) {
    if (!text?.trim()) return;
    this._synth.cancel();
    const u = new SpeechSynthesisUtterance(text.trim());
    u.rate = 1.0; u.pitch = 1.0; u.volume = 1.0;
    if (this._voice) u.voice = this._voice;
    this._synth.speak(u);
  }
  stop() { this._synth.cancel(); }
}
