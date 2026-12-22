function compareCases(cases, comparison, order, outcome = "all", search = "") {
  const baseline = ["hybrid", "reference"].includes(comparison) ? "bm25" : "reference";
  const ranked = comparison === "hybrid";
  if (!ranked && order === "rank") order = "sample";

  const query = search.toLowerCase();
  const rows = [];
  let total = 0;
  for (const q of cases) {
    const left = q.conditions[baseline];
    const right = q.conditions[comparison];
    if (!right) continue;
    total++;
    const change = right.em === left.em ? "same" : right.em ? "gain" : "loss";
    const sourceRefusal = right.source_in_input && right.label === "refusal";
    if (outcome === "refusal" && !sourceRefusal) continue;
    if (outcome === "miss" && right.source_in_input) continue;
    if (["same", "gain", "loss"].includes(outcome) && outcome !== change) continue;
    if (query) {
      const text = [q.question, q.id, ...q.answers, left.answer, right.answer].join(" ");
      if (!text.toLowerCase().includes(query)) continue;
    }
    rows.push({ q, left, right, change });
  }

  if (order === "alpha") {
    rows.sort((a, b) => a.q.question.localeCompare(b.q.question));
  } else if (order === "rank") {
    // A missing source is somewhere beyond the top 100.
    const gap = ({ q }) => Math.abs((q.ranks.bm25 ?? 101) - (q.ranks.hybrid ?? 101));
    rows.sort((a, b) => gap(b) - gap(a));
  }
  return { rows, total, baseline, ranked, order };
}

function sourceOutcomes(study) {
  // Source-status bits are BM25 then hybrid. Columns are neither, gain, loss, both.
  return [
    ["01", "Hybrid only"],
    ["10", "BM25 only"],
    ["11", "Both"],
    ["00", "Neither"],
  ].map(([key, label]) => {
    const [misses, gains, losses, retained] = study.transitions.source[key] ?? [0, 0, 0, 0];
    return [label, misses + gains + losses + retained, gains, losses];
  });
}

function rankedMethods(runs, methods, cutoff) {
  return methods
    .map((method) => {
      const { metrics, n } = runs[method];
      const rate = metrics["hit" + cutoff];
      return { method, rate, hits: Math.round(rate * n) };
    })
    .sort((a, b) => b.rate - a.rate);
}

function sourceDeltas(runs, cutoffs) {
  return cutoffs.map((k) => {
    const hits = (method) => Math.round(runs[method].metrics["hit" + k] * runs[method].n);
    return hits("hybrid") - hits("bm25");
  });
}

if (typeof module !== "undefined")
  module.exports = { compareCases, sourceOutcomes, rankedMethods, sourceDeltas };
