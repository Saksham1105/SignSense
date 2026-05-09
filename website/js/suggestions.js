/**
 * suggestions.js — Word autocomplete dictionary
 */

const DICTIONARY = [
  ['hello',100],['help',100],['what',95],['is',95],['name',90],
  ['hereditary',80],['song',80],['bairan',80],['hi',95],['how',90],
  ['are',90],['you',90],['yes',90],['no',90],['okay',88],['please',88],
  ['thank',85],['thanks',85],['sorry',85],['good',85],['bad',80],
  ['morning',80],['night',80],['bye',80],['see',75],['me',75],
  ['my',75],['your',75],['the',75],['and',75],['can',70],['do',70],
  ['want',70],['need',70],['like',70],['love',70],['happy',70],
  ['eat',65],['drink',65],['water',65],['food',65],['go',65],
  ['come',65],['stop',65],['wait',65],['look',65],['speak',60],
  ['sign',60],['language',55],['learn',55],['school',55],['work',55],
  ['home',55],['family',55],['friend',55],['time',50],['today',50],
  ['where',50],['when',50],['why',50],['who',50],['this',50],['that',50],
];

export class Suggestions {
  constructor() {
    this._dict = new Map(DICTIONARY.map(([w, wt]) => [w.toLowerCase(), wt]));
  }
  getSuggestions(prefix) {
    if (!prefix || prefix.length < 1) return [];
    const lc = prefix.toLowerCase();
    const matches = [];
    for (const [word, weight] of this._dict) {
      if (word.startsWith(lc) && word !== lc) matches.push({ word, weight });
    }
    matches.sort((a, b) => b.weight - a.weight);
    return matches.slice(0, 5).map(m => m.word.toUpperCase());
  }
}
