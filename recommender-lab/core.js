// Recommender Lab core: Adomavicius and Tuzhilin (2005) on a toy ratings table.
// The same 5 x 6 ratings table and the same formulas as the companion notebook
// (recommenders.ipynb), so the numbers match exactly: user-based 3.91,
// item-based 4.56, content-based 3.25, hybrid 3.58 for Ana and Steel Harbor.
// Plain JavaScript, no dependencies. Works in the browser and in Node for testing.

const USERS = ["Ana", "Ben", "Cara", "Dan", "Eve"];
const MOVIES = ["Space Chase", "Laugh Riot", "Quiet River", "Steel Harbor", "Banana Split", "Night Verdict"];
const GENRE_NAMES = ["Action", "Comedy", "Drama"];
// Columns: [Action, Comedy, Drama]. Steel Harbor is Action + Drama.
const GENRES = [[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,0],[0,0,1]];
// null means: not rated yet. The holes are the job.
const R = [
  [5,   4,   2,   null, null, 1],
  [5,   4,   1,   5,    null, 2],
  [1,   2,   5,   2,    null, 5],
  [4,   5,   2,   4,    5,    null],
  [null, 1,  4,   null, 2,    4],
];

function isRated(x) { return x !== null && x !== undefined; }
function meanOf(vals) { return vals.reduce((a, b) => a + b, 0) / vals.length; }
function userMean(table, u) { return meanOf(table[u].filter(isRated)); }

// Indices where both rows have a rating, with the two rating lists over them.
function coRated(a, b) {
  const idx = [], x = [], y = [];
  for (let j = 0; j < a.length; j++) if (isRated(a[j]) && isRated(b[j])) { idx.push(j); x.push(a[j]); y.push(b[j]); }
  return { idx, x, y };
}
function cosineSim(a, b) {
  const { x, y } = coRated(a, b);
  if (!x.length) return null;
  let dot = 0, sx = 0, sy = 0;
  for (let i = 0; i < x.length; i++) { dot += x[i] * y[i]; sx += x[i] * x[i]; sy += y[i] * y[i]; }
  return dot / Math.sqrt(sx * sy);
}
function pearsonSim(a, b) {
  const { x, y } = coRated(a, b);
  if (x.length < 2) return null;
  const mx = meanOf(x), my = meanOf(y);
  let num = 0, sx = 0, sy = 0;
  for (let i = 0; i < x.length; i++) { const dx = x[i] - mx, dy = y[i] - my; num += dx * dy; sx += dx * dx; sy += dy * dy; }
  const den = Math.sqrt(sx * sy);
  return den === 0 ? null : num / den;
}
// Pearson between two columns of the table, over users who rated both.
function itemPearson(table, j, k) {
  const a = [], b = [];
  for (let u = 0; u < table.length; u++) if (isRated(table[u][j]) && isRated(table[u][k])) { a.push(table[u][j]); b.push(table[u][k]); }
  if (a.length < 2) return null;
  const ma = meanOf(a), mb = meanOf(b);
  let num = 0, sa = 0, sb = 0;
  for (let i = 0; i < a.length; i++) { const da = a[i] - ma, db = b[i] - mb; num += da * db; sa += da * da; sb += db * db; }
  const den = Math.sqrt(sa * sb);
  return den === 0 ? null : num / den;
}

// User-based CF: the paper's adjusted weighted sum (equation 10c).
// Returns { pred, terms } or null when nobody who rated the item can be compared.
function userPredict(table, u, j) {
  const terms = [];
  let num = 0, den = 0;
  for (let v = 0; v < table.length; v++) {
    if (v === u || !isRated(table[v][j])) continue;
    const s = pearsonSim(table[u], table[v]);
    if (s === null) continue;
    const dev = table[v][j] - userMean(table, v);
    terms.push({ user: v, sim: s, rating: table[v][j], mean: userMean(table, v), dev, contrib: s * dev });
    num += s * dev; den += Math.abs(s);
  }
  if (!terms.length || den === 0) return null;
  return { pred: userMean(table, u) + num / den, base: userMean(table, u), num, den, terms };
}

// Item-based CF: weighted average of the user's own ratings of the items
// positively similar to the target item.
function itemPredict(table, u, j) {
  const terms = [];
  let num = 0, den = 0;
  for (let k = 0; k < table[u].length; k++) {
    if (k === j || !isRated(table[u][k])) continue;
    const s = itemPearson(table, j, k);
    if (s === null) continue;
    terms.push({ item: k, sim: s, rating: table[u][k], used: s > 0 });
    if (s > 0) { num += s * table[u][k]; den += s; }
  }
  if (den === 0) return { pred: null, terms };
  return { pred: num / den, num, den, terms };
}

// Content-based: the user's per-genre mean ratings form the profile; a movie's
// score is the average of the profile over the genres the movie has.
// genres defaults to the lab's GENRES; pass a genre vector for a brand-new movie.
function genreProfile(table, u, genres) {
  const G = genres || GENRES;
  const prof = [];
  for (let g = 0; g < 3; g++) {
    const vals = [];
    for (let k = 0; k < table[u].length; k++) if (G[k][g] === 1 && isRated(table[u][k])) vals.push(table[u][k]);
    prof.push(vals.length ? meanOf(vals) : null);
  }
  return prof;
}
function contentPredict(table, u, j, genres, targetGenres) {
  const G = genres || GENRES;
  const prof = genreProfile(table, u, G);
  const tg = targetGenres || G[j];
  const scores = [];
  for (let g = 0; g < 3; g++) if (tg[g] === 1 && prof[g] !== null) scores.push(prof[g]);
  if (!scores.length) return null;
  return { pred: meanOf(scores), profile: prof, scores };
}

function filledCount(table) {
  let f = 0, t = 0;
  for (const row of table) for (const x of row) { t++; if (isRated(x)) f++; }
  return { filled: f, total: t };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { USERS, MOVIES, GENRE_NAMES, GENRES, R, userMean, cosineSim, pearsonSim,
    itemPearson, userPredict, itemPredict, genreProfile, contentPredict, filledCount };
}
