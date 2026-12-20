/**
 * Small fuzzy matcher for the command palette and the settings search.
 *
 * A query is split on whitespace and every token has to match somewhere in
 * the item. A token matches a field as a word prefix ("gen" -> "Generate"),
 * as a substring, or as an in-order subsequence of letters ("gnrt" ->
 * "Generate"). Synonyms ("tts", "speak") are plain extra fields on the item.
 */

export interface Searchable {
  /** What the user sees. Matches here outrank everything else. */
  label: string;
  /** Synonyms and aliases the user might type instead of the label. */
  keywords?: readonly string[];
  /** Secondary text (descriptions, breadcrumbs). Weakest signal. */
  detail?: string;
}

const LABEL_WEIGHT = 1;
const KEYWORD_WEIGHT = 0.8;
const DETAIL_WEIGHT = 0.5;

/** Lowercase, strip diacritics and collapse separators so "Cafe", "café" and "cafe-x" compare alike. */
export function normalize(text: string): string {
  return text
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[\s_\-./]+/g, ' ')
    .trim();
}

function wordStarts(haystack: string): number[] {
  const starts: number[] = [];
  for (let i = 0; i < haystack.length; i++) {
    if (i === 0 || haystack[i - 1] === ' ') starts.push(i);
  }
  return starts;
}

/**
 * Score one normalized token against one normalized field. 0 means no match.
 * Only the label may match in the middle of a word; synonyms and detail text
 * must match from the start of a word so "gen" does not find "agents".
 */
function scoreToken(token: string, haystack: string, allowSubstring: boolean): number {
  if (!haystack) return 0;

  if (haystack === token) return 100;

  const starts = wordStarts(haystack);
  if (haystack.startsWith(token)) return 90;
  if (starts.some((start) => haystack.startsWith(token, start))) return 75;
  if (token.length < 2) return 0;
  if (allowSubstring && haystack.includes(token)) return 50;

  // Subsequence match ("gnrt" -> "generate"): only for tokens long enough to
  // be meaningful, starting at a word boundary and with the letters close
  // together, so scattered letters in long text do not count as a match.
  if (token.length < 3) return 0;
  let best = 0;
  for (const first of starts) {
    if (haystack[first] !== token[0]) continue;
    let pos = first;
    let last = -1;
    for (const ch of token) {
      const next = haystack.indexOf(ch, pos);
      if (next < 0) {
        last = -1;
        break;
      }
      last = next;
      pos = next + 1;
    }
    if (last < 0) continue;
    const span = last - first + 1;
    if (span > token.length * 2) continue;
    best = Math.max(best, Math.max(1, 30 - (span - token.length) * 3));
  }
  return best;
}

/**
 * Score an item for a query. 0 means "does not match"; higher is better.
 * An empty query matches everything with a score of 1.
 */
export function matchScore(query: string, item: Searchable): number {
  const tokens = normalize(query).split(' ').filter(Boolean);
  if (tokens.length === 0) return 1;

  const label = normalize(item.label);
  const keywords = (item.keywords ?? []).map(normalize);
  const detail = item.detail ? normalize(item.detail) : '';

  let total = 0;
  for (const token of tokens) {
    let best = scoreToken(token, label, true) * LABEL_WEIGHT;
    for (const keyword of keywords) {
      best = Math.max(best, scoreToken(token, keyword, false) * KEYWORD_WEIGHT);
    }
    if (detail) best = Math.max(best, scoreToken(token, detail, false) * DETAIL_WEIGHT);
    if (best === 0) return 0;
    total += best;
  }
  return total / tokens.length;
}

/** Filter and order items by score; ties keep their original order. */
export function rankItems<T extends Searchable>(query: string, items: readonly T[]): T[] {
  if (!normalize(query)) return [...items];
  return items
    .map((item, order) => ({ item, order, score: matchScore(query, item) }))
    .filter((entry) => entry.score > 0)
    .sort((a, b) => b.score - a.score || a.order - b.order)
    .map((entry) => entry.item);
}

/** Does every token of the query appear in the text as a substring? Used to filter long settings rows. */
export function textContainsQuery(query: string, text: string): boolean {
  const tokens = normalize(query).split(' ').filter(Boolean);
  if (tokens.length === 0) return true;
  const haystack = normalize(text);
  return tokens.every((token) => haystack.includes(token));
}
