const assert = require("node:assert/strict");
const test = require("node:test");
const {
  compareCases,
  sourceOutcomes,
  rankedMethods,
  sourceDeltas,
} = require("../scripts/comparison.js");

test("rank sort uses the top-100 boundary and resets for supplied passages", () => {
  const conditions = { bm25: {}, hybrid: {}, reference: {}, mixed: {}, empty: {}, notice: {} };
  const cases = [
    { question: "B", ranks: { bm25: 2, hybrid: 1 }, conditions },
    { question: "A", ranks: { bm25: null, hybrid: 1 }, conditions },
  ];
  const hybrid = compareCases(cases, "hybrid", "rank");
  assert.equal(hybrid.ranked, true);
  assert.equal(hybrid.rows[0].q, cases[1]);
  for (const comparison of ["reference", "mixed", "empty", "notice"]) {
    const result = compareCases(cases, comparison, "rank");
    assert.equal(result.ranked, false);
    assert.equal(result.order, "sample");
    assert.equal(result.rows[0].q, cases[0]);
    assert.equal(compareCases(cases, comparison, "alpha").rows[0].q, cases[1]);
  }
});

test("filters compare controls to reference and count only available pairs", () => {
  const miss = { em: 0, label: "refusal", answer: "ABSTAIN", source_in_input: false };
  const match = { em: 1, label: "match", answer: "Pier B", source_in_input: true };
  const conditions = {
    bm25: miss,
    reference: match,
    mixed: { ...miss, source_in_input: true },
    empty: miss,
  };
  const cases = [
    { id: "1", question: "Where?", answers: ["B"], conditions },
    { conditions: { bm25: miss, reference: match } },
  ];
  const result = compareCases(cases, "mixed", "sample", "loss", "pier");
  assert.equal(result.total, 1);
  assert.equal(result.rows[0].q, cases[0]);
  assert.equal(compareCases(cases, "reference", "sample", "gain").rows.length, 2);
  assert.equal(compareCases(cases, "mixed", "sample", "refusal").rows.length, 1);
  assert.equal(compareCases(cases, "empty", "sample", "refusal").rows.length, 0);
  assert.equal(compareCases(cases, "empty", "sample", "miss").rows.length, 1);
});

test("source gains and exact matches are separate, even when both answers match", () => {
  const study = {
    transitions: { source: { "01": [1, 2, 3, 4], 10: [0, 1, 2, 3], "00": [4, 1, 0, 1] } },
  };
  assert.deepEqual(sourceOutcomes(study), [
    ["Hybrid only", 10, 2, 3],
    ["BM25 only", 6, 1, 2],
    ["Both", 0, 0, 0],
    ["Neither", 6, 1, 0],
  ]);
});

test("changing the cutoff reorders retrievers and preserves the denominator", () => {
  const runs = {
    a: { n: 7, metrics: { hit1: 3 / 7, hit5: 4 / 7 } },
    b: { n: 7, metrics: { hit1: 2 / 7, hit5: 5 / 7 } },
  };
  const methods = ["a", "b"];
  assert.deepEqual(sourceDeltas({ bm25: runs.a, hybrid: runs.b }, [1, 5]), [-1, 1]);
  assert.deepEqual(rankedMethods(runs, methods, 1)[0], { method: "a", rate: 3 / 7, hits: 3 });
  assert.deepEqual(rankedMethods(runs, methods, 5)[0], { method: "b", rate: 5 / 7, hits: 5 });
  assert.deepEqual(methods, ["a", "b"]);
});
