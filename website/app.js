/**
 * app.js — SignSense Website Main Orchestrator
 * No chrome.runtime, no extensions API — pure web app
 */

import { HandDetector }        from './js/detector.js';
import { preprocessLandmarks } from './js/preprocess.js';
import { loadPredictor }       from './js/predictor.js';
import { SentenceBuilder }     from './js/sentenceBuilder.js';
import { Suggestions }         from './js/suggestions.js';
import { Speech }              from './js/speech.js';

// ── DOM ───────────────────────────────────────────────────────────────────────
const videoEl         = document.getElementById('cameraFeed');
const statusPill      = document.getElementById('statusPill');
const statusText      = document.getElementById('statusText');
const detectedSign    = document.getElementById('detectedSign');
const confidenceFill  = document.getElementById('confidenceFill');
const confidenceText  = document.getElementById('confidenceText');
const frameModeEl     = document.getElementById('frameMode');
const wordDisplay     = document.getElementById('wordDisplay');
const wordLengthBadge = document.getElementById('wordLengthBadge');
const sentenceDisplay = document.getElementById('sentenceDisplay');
const wordCountBadge  = document.getElementById('wordCountBadge');
const suggestionsList = document.getElementById('suggestionsList');
const toggleCamBtn    = document.getElementById('toggleCamBtn');
const speakBtn        = document.getElementById('speakBtn');
const copyBtn         = document.getElementById('copyBtn');
const clearBtn        = document.getElementById('clearBtn');
const noCameraMsg     = document.getElementById('noCameraMsg');
const statLetters     = document.getElementById('statLetters');
const statWords       = document.getElementById('statWords');
const statSigns       = document.getElementById('statSigns');
const statModel       = document.getElementById('statModel');

// ── Modules ───────────────────────────────────────────────────────────────────
const speech          = new Speech();
const detector        = new HandDetector();
const suggestions     = new Suggestions();
const sentenceBuilder = new SentenceBuilder((text) => speech.speak(text));

let predictor    = null;
let stream       = null;
let isRunning    = false;
let rafId        = null;
let totalSigns   = 0;
const COMMANDS   = new Set(['SPACE','DELETE','CLEAR','SPEAK']);

// ── Helpers ───────────────────────────────────────────────────────────────────
function setStatus(state, text) {
  statusPill.className   = `status-pill ${state}`;
  statusText.textContent = text;
}

function formatConf(score) { return (score * 100).toFixed(1) + '%'; }

function renderSuggestions(prefix) {
  const list = suggestions.getSuggestions(prefix);
  if (!list.length) {
    suggestionsList.innerHTML = '<span class="sugg-empty">No suggestions…</span>';
    return;
  }
  suggestionsList.innerHTML = '';
  for (const word of list) {
    const chip = document.createElement('button');
    chip.className   = 'suggestion-chip';
    chip.textContent = word;
    chip.addEventListener('click', () => {
      sentenceBuilder.sentence    = (sentenceBuilder.sentence + ' ' + word).trim();
      sentenceBuilder.currentWord = '';
      updateUI();
    });
    suggestionsList.appendChild(chip);
  }
}

function updateUI() {
  const { currentWord, sentence } = sentenceBuilder.getState();

  wordDisplay.innerHTML = currentWord
    ? `${currentWord}<span class="cursor"></span>`
    : '<span class="cursor"></span>';

  wordLengthBadge.textContent =
    `${currentWord.length} letter${currentWord.length !== 1 ? 's' : ''}`;

  const wc = sentence.trim() ? sentence.trim().split(/\s+/).length : 0;
  sentenceDisplay.textContent = sentence || 'Your sentence will appear here…';
  wordCountBadge.textContent  = `${wc} word${wc !== 1 ? 's' : ''}`;

  // Stats
  const allText  = (sentence + ' ' + currentWord).trim();
  const letters  = allText.replace(/\s/g, '').length;
  statLetters.textContent = letters;
  statWords.textContent   = wc;

  renderSuggestions(currentWord);
}

// ── Camera ────────────────────────────────────────────────────────────────────
async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
    audio: false
  });
  videoEl.srcObject = stream;
  await new Promise((resolve) => { videoEl.onloadedmetadata = resolve; });
  await videoEl.play();
}

function stopCamera() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  videoEl.srcObject = null;
}

function cameraReady() {
  return stream && videoEl.readyState >= HTMLMediaElement.HAVE_METADATA && videoEl.videoWidth > 0;
}

// ── Frame loop ────────────────────────────────────────────────────────────────
async function frameLoop() {
  if (!isRunning) return;

  if (cameraReady()) {
    try {
      await detector.sendFrame(videoEl);
      const landmarks = detector.getLandmarks();

      if (landmarks) {
        frameModeEl.textContent = '✋ Hand detected';
        const features = preprocessLandmarks(landmarks);
        const result   = predictor ? predictor.predict(features) : { label: null, confidence: 0 };
        const conf     = result.confidence || 0;

        confidenceFill.style.width = (conf * 100) + '%';
        confidenceText.textContent = formatConf(conf);

        if (result.label && result.label !== 'NOTHING') {
          detectedSign.textContent = result.label;
          detectedSign.className   = COMMANDS.has(result.label)
            ? 'det-sign command' : 'det-sign';

          const changed = sentenceBuilder.push(result.label);
          if (changed) {
            totalSigns++;
            statSigns.textContent = totalSigns;
            updateUI();
          }
        } else {
          detectedSign.textContent   = '–';
          detectedSign.className     = 'det-sign';
          confidenceFill.style.width = '0%';
          confidenceText.textContent = '0%';
          sentenceBuilder.push(null);
        }
      } else {
        frameModeEl.textContent    = 'Show your hand…';
        detectedSign.textContent   = '–';
        detectedSign.className     = 'det-sign';
        confidenceFill.style.width = '0%';
        confidenceText.textContent = '0%';
        sentenceBuilder.push(null);
      }
    } catch (err) {
      console.error('[SignSense] Frame error:', err);
    }
  }

  rafId = requestAnimationFrame(frameLoop);
}

// ── Init ──────────────────────────────────────────────────────────────────────
async function init() {
  setStatus('loading', 'Requesting camera…');
  noCameraMsg.classList.add('hidden');
  videoEl.classList.remove('hidden');
  sentenceDisplay.style.color    = '';
  sentenceDisplay.style.fontSize = '';

  try {
    await startCamera();
    setStatus('loading', 'Loading MediaPipe…');

    await detector.init();
    setStatus('loading', 'Loading trained model…');

    predictor = await loadPredictor();
    statModel.textContent = 'Neural Net';

    setStatus('active', '✅ Ready — Sign now!');
    isRunning = true;
    rafId = requestAnimationFrame(frameLoop);
    console.log('[SignSense] Pipeline running ✅');

  } catch (err) {
    setStatus('error', 'Error');
    console.error('[SignSense] Init error:', err);
    detectedSign.textContent       = '✕';
    frameModeEl.textContent        = 'Failed to start';
    sentenceDisplay.textContent    = err.message;
    sentenceDisplay.style.color    = 'var(--danger)';
    sentenceDisplay.style.fontSize = '12px';
    toggleCamBtn.textContent       = '🔄 Retry';
    toggleCamBtn.classList.remove('active');
  }
}

// ── Buttons ───────────────────────────────────────────────────────────────────
toggleCamBtn.addEventListener('click', async () => {
  if (stream) {
    isRunning = false;
    cancelAnimationFrame(rafId);
    stopCamera();
    await detector.close();
    videoEl.classList.add('hidden');
    noCameraMsg.classList.remove('hidden');
    toggleCamBtn.textContent = '▶ Start';
    toggleCamBtn.classList.remove('active');
    setStatus('loading', 'Stopped');
    frameModeEl.textContent  = 'Idle';
    detectedSign.textContent = '–';
  } else {
    toggleCamBtn.textContent = '⏹ Stop';
    toggleCamBtn.classList.add('active');
    await init();
  }
});

speakBtn.addEventListener('click', () => {
  const { currentWord, sentence } = sentenceBuilder.getState();
  const text = [sentence, currentWord].filter(Boolean).join(' ').trim();
  speech.speak(text || 'Nothing to speak yet. Start signing!');
});

copyBtn.addEventListener('click', async () => {
  const { currentWord, sentence } = sentenceBuilder.getState();
  const text = [sentence, currentWord].filter(Boolean).join(' ').trim();
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    copyBtn.textContent = '✅ Copied!';
  } catch {
    copyBtn.textContent = '❌ Failed';
  }
  setTimeout(() => { copyBtn.innerHTML = '📋 Copy'; }, 2000);
});

clearBtn.addEventListener('click', () => {
  sentenceBuilder.reset();
  totalSigns = 0;
  statSigns.textContent   = '0';
  statLetters.textContent = '0';
  statWords.textContent   = '0';
  updateUI();
  detectedSign.textContent   = '–';
  confidenceFill.style.width = '0%';
  confidenceText.textContent = '0%';
});

window.addEventListener('beforeunload', () => {
  isRunning = false;
  cancelAnimationFrame(rafId);
  stopCamera();
  detector.close();
  speech.stop();
});

// ── Boot ──────────────────────────────────────────────────────────────────────
init();
