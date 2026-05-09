/**
 * commands.js — Special ASL command handlers
 */

export const COMMAND_LABELS = new Set(['SPACE', 'DELETE', 'CLEAR', 'SPEAK']);
export function isCommand(label) { return COMMAND_LABELS.has(label); }

export function applyCommand(command, state, speakFn) {
  let { currentWord, sentence } = state;
  switch (command) {
    case 'SPACE':
      if (currentWord.trim()) { sentence = (sentence + ' ' + currentWord).trim(); currentWord = ''; }
      break;
    case 'DELETE':
      if (currentWord.length > 0) { currentWord = currentWord.slice(0, -1); }
      else if (sentence.length > 0) {
        const parts = sentence.split(' ');
        currentWord = parts.pop();
        sentence = parts.join(' ');
      }
      break;
    case 'CLEAR':
      currentWord = ''; sentence = '';
      break;
    case 'SPEAK':
      const text = sentence ? sentence + (currentWord ? ' ' + currentWord : '') : currentWord;
      if (text.trim()) speakFn(text);
      break;
  }
  return { currentWord, sentence };
}
