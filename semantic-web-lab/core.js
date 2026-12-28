// Semantic Web Lab core: Berners-Lee, Hendler and Lassila (2001), "The
// Semantic Web," on the same toys and the same numbers as the companion
// notebook (semantic-web.ipynb). Two miniatures: a keyword-search demo on
// three documents that all mention "Cook," and a tiny university triple
// store (14 fact triples plus 3 ontology triples) with a triple-pattern
// query engine and forward-chaining inference over subclass and
// subproperty rules. Plain JavaScript, no dependencies. Works in the
// browser and in Node.

// Names are URIs. The ex: prefix stands for http://example.org/uni#,
// rdf: and rdfs: for the W3C vocabularies. The short prefixed forms are
// what the notebook and lab print; expand() shows the full URI.
const PREFIXES = {
  ex: 'http://example.org/uni#',
  rdf: 'http://www.w3.org/1999/02/22-rdf-syntax-ns#',
  rdfs: 'http://www.w3.org/2000/01/rdf-schema#'
};
function expand(name) {
  const i = name.indexOf(':');
  const p = name.slice(0, i);
  return PREFIXES[p] ? PREFIXES[p] + name.slice(i + 1) : name;
}

// Step 1 toy: three documents, one ambiguous keyword. The paper's own
// example is finding Ms. Cook without the pages about cooks, cooking,
// and the Cook Islands.
const DOCS = [
  { id: 'ex:doc1', title: 'How to cook rice: a beginner guide to cooking' },
  { id: 'ex:doc2', title: 'Visit the Cook Islands: beaches, resorts, and lagoons' },
  { id: 'ex:doc3', title: 'Dr. Elena Cook, professor of biology' }
];
// What each document is about, stated as triples with URIs, so the three
// senses of "Cook" are three different names, not one ambiguous word.
const ABOUT = [
  ['ex:doc1', 'ex:about', 'ex:Cooking'],
  ['ex:doc2', 'ex:about', 'ex:CookIslands'],
  ['ex:doc3', 'ex:about', 'ex:ElenaCook']
];
function keywordSearch(word) {
  const w = word.toLowerCase();
  return DOCS.filter(d => d.title.toLowerCase().includes(w));
}

// Step 2 toy: a tiny university. 14 fact triples.
const FACTS = [
  ['ex:alice', 'rdf:type', 'ex:Person'],
  ['ex:bob', 'rdf:type', 'ex:Person'],
  ['ex:carol', 'rdf:type', 'ex:Person'],
  ['ex:is809', 'rdf:type', 'ex:GraduateCourse'],
  ['ex:is698', 'rdf:type', 'ex:GraduateCourse'],
  ['ex:cmsc691', 'rdf:type', 'ex:GraduateCourse'],
  ['ex:umbc', 'rdf:type', 'ex:University'],
  ['ex:alice', 'ex:teaches', 'ex:is809'],
  ['ex:bob', 'ex:teaches', 'ex:cmsc691'],
  ['ex:carol', 'ex:enrolledIn', 'ex:is809'],
  ['ex:carol', 'ex:enrolledIn', 'ex:is698'],
  ['ex:is809', 'ex:offeredBy', 'ex:umbc'],
  ['ex:is698', 'ex:offeredBy', 'ex:umbc'],
  ['ex:cmsc691', 'ex:offeredBy', 'ex:umbc']
];
// The ontology is itself triples: a taxonomy (subClassOf) and property
// hierarchy (subPropertyOf). 3 ontology triples, 17 stored in total.
const ONTOLOGY = [
  ['ex:GraduateCourse', 'rdfs:subClassOf', 'ex:Course'],
  ['ex:teaches', 'rdfs:subPropertyOf', 'ex:affiliatedWith'],
  ['ex:enrolledIn', 'rdfs:subPropertyOf', 'ex:affiliatedWith']
];
const STORE = FACTS.concat(ONTOLOGY);

// Step 3: triple-pattern matching. A pattern is a triple where any slot
// starting with '?' is a variable. query() joins several patterns on
// shared variables, SPARQL-style (SPARQL itself was standardized in
// 2008, after the paper; the pattern idea is the paper's).
function isVar(x) { return typeof x === 'string' && x.startsWith('?'); }
function matchPattern(pattern, triples) {
  const out = [];
  for (const t of triples) {
    const binding = {};
    let ok = true;
    for (let i = 0; i < 3; i++) {
      if (isVar(pattern[i])) {
        if (binding[pattern[i]] !== undefined && binding[pattern[i]] !== t[i]) {
          ok = false; break;
        }
        binding[pattern[i]] = t[i];
      } else if (pattern[i] !== t[i]) { ok = false; break; }
    }
    if (ok) out.push({ binding, triple: t });
  }
  return out;
}
function query(patterns, triples) {
  let rows = [{ binding: {}, matched: [] }];
  for (const pattern of patterns) {
    const next = [];
    for (const row of rows) {
      // Substitute variables already bound by earlier patterns.
      const p = pattern.map(x =>
        isVar(x) && row.binding[x] !== undefined ? row.binding[x] : x);
      for (const m of matchPattern(p, triples)) {
        next.push({
          binding: Object.assign({}, row.binding, m.binding),
          matched: row.matched.concat([m.triple])
        });
      }
    }
    rows = next;
  }
  return rows;
}

// Step 4: forward chaining. Two inference rules, stated once:
//   subclass:    x type C, C subClassOf D  =>  x type D
//   subproperty: x p y,    p subPropertyOf q  =>  x q y
// Apply both to the whole store, add whatever is new, repeat until a
// round adds nothing (the fixpoint). Returns the rounds and the closure.
function infer(triples) {
  const key = t => t.join(' ');
  const known = new Set(triples.map(key));
  const all = triples.slice();
  const rounds = [];
  for (;;) {
    const fresh = [];
    const add = t => {
      if (!known.has(key(t))) { known.add(key(t)); fresh.push(t); }
    };
    for (const t of all) {
      if (t[1] === 'rdf:type') {
        for (const o of all) {
          if (o[1] === 'rdfs:subClassOf' && o[0] === t[2]) {
            add([t[0], 'rdf:type', o[2]]);
          }
        }
      }
      for (const o of all) {
        if (o[1] === 'rdfs:subPropertyOf' && o[0] === t[1]) {
          add([t[0], o[2], t[2]]);
        }
      }
    }
    rounds.push(fresh);
    if (fresh.length === 0) break;
    for (const t of fresh) all.push(t);
  }
  return { rounds, closure: all, inferred: all.slice(triples.length) };
}

// The four preset queries used in the notebook and the lab.
const QUERIES = {
  teaches: [['?who', 'ex:teaches', '?course']],
  join: [['?student', 'ex:enrolledIn', '?course'],
         ['?prof', 'ex:teaches', '?course']],
  course: [['?x', 'rdf:type', 'ex:Course']],
  affiliated: [['?who', 'ex:affiliatedWith', '?what']]
};

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { PREFIXES, expand, DOCS, ABOUT, keywordSearch,
    FACTS, ONTOLOGY, STORE, isVar, matchPattern, query, infer, QUERIES };
}
