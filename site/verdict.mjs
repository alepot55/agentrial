// The verdict of `agentrial skill`, for the browser. Same test as
// agentrial/skill_effect.py: tests/test_site.py checks that they agree.

const SKILL = ["with_skill", "new_skill"];
const BASELINE = ["without_skill", "old_skill"];
const ALPHA = 0.05;
const MAX_PLANNED_RUNS = 100;
const REACH = 1.959964 + 0.84;

const sum = (xs) => xs.reduce((a, b) => a + b, 0);
const mean = (xs) => sum(xs) / xs.length;
const gcd = (a, b) => (b ? gcd(b, a % b) : Math.abs(a));
const positive = (x) => (typeof x === "number" && Number.isFinite(x) && x > 0 ? x : null);

function choose(n, k) {
  let ways = 1;
  for (let i = 1; i <= k; i++) ways = (ways * (n - k + i)) / i;
  return ways;
}

// How often each sum comes up when `size` of the scores are drawn
function shareOfSums(scores, size) {
  const top = sum([...scores].sort((a, b) => b - a).slice(0, size));
  const ways = Array.from({ length: size + 1 }, () => new Float64Array(top + 1));
  ways[0][0] = 1;
  for (const score of scores)
    for (let k = size; k > 0; k--)
      for (let s = top; s >= score; s--) ways[k][s] += ways[k - 1][s - score];
  const all = choose(scores.length, size);
  return ways[size].map((w) => w / all);
}

function convolve(a, b) {
  const out = new Float64Array(a.length + b.length - 1);
  for (let j = 0; j < b.length; j++)
    if (b[j]) for (let i = 0; i < a.length; i++) out[i + j] += a[i] * b[j];
  return out;
}

// Deals the runs of each case to the two sides in every way. Returns the exact two-sided
// p-value, and the share of the deals for each sum of the scores of the second side.
export function deal(cases) {
  const rounded = cases.map((sides) => sides.map((runs) => runs.map((s) => Math.round(s * 1000))));
  let unit = 0;
  for (const [a, b] of rounded) for (const s of [...a, ...b]) unit = gcd(unit, s - a[0]);
  unit ||= 1;
  let distribution = new Float64Array([1]);
  let seen = 0;
  let expected = 0;
  for (const [a, b] of rounded) {
    const lowest = Math.min(...a, ...b);
    const scores = [...a, ...b].map((s) => (s - lowest) / unit);
    if (!scores.some(Boolean)) continue;
    distribution = convolve(distribution, shareOfSums(scores, b.length));
    seen += sum(scores.slice(a.length));
    expected += (sum(scores) * b.length) / scores.length;
  }
  const distance = Math.abs(seen - expected) - 1e-6;
  let p = 0;
  distribution.forEach((share, i) => {
    if (Math.abs(i - expected) >= distance) p += share;
  });
  return { p: Math.min(1, p), distribution, seen, expected, unit: unit / 1000 };
}

export const permutationTest = (cases) => deal(cases).p;

// The deals by the difference they give, in points, in at most `most` columns. Null when the
// sides have different numbers of runs, because then a sum does not say the difference.
export function dealsByPoints(cases, most = 41) {
  const runs = cases[0][0].length;
  if (cases.some(([a, b]) => a.length !== runs || b.length !== runs)) return null;
  const { distribution, seen, expected, unit } = deal(cases);
  const points = (i) => ((i - expected) * unit * 200) / (runs * cases.length);
  const far = Math.abs(seen - expected) - 1e-6;
  const used = [...distribution.keys()].filter((i) => distribution[i] > 0);
  const top = Math.max(...used.map((i) => Math.abs(points(i))));
  const step = used.length <= most ? null : (2 * top) / (most - 1);
  const columns = new Map();
  for (const i of used) {
    const at = step ? Math.round(points(i) / step) * step : points(i);
    const key = at.toFixed(6);
    const column = columns.get(key) ?? { points: at, share: 0, far: 0 };
    column.share += distribution[i];
    if (Math.abs(i - expected) >= far) column.far += distribution[i];
    columns.set(key, column);
  }
  const ways = cases.reduce((all, [a, b]) => all * choose(a.length + b.length, b.length), 1);
  return { columns: [...columns.values()], ways, seen: points(seen) };
}

function runsNeeded(cases) {
  const difference = Math.abs(sum(cases.map(([a, b]) => mean(b) - mean(a))));
  if (difference < 1e-9) return null;
  let noise = 0;
  let informative = 0;
  for (const [a, b] of cases) {
    const all = [...a, ...b];
    const middle = mean(all);
    noise += mean(all.map((s) => (s - middle) ** 2));
    informative += new Set(all).size > 1;
  }
  let runs = Math.max(1, Math.ceil(2 * noise * (REACH / difference) ** 2));
  while ((2 / choose(2 * runs, runs)) ** informative >= ALPHA) runs++;
  runs = Math.max(runs, 1 + Math.min(...cases.flat().map((side) => side.length)));
  return runs <= MAX_PLANNED_RUNS ? runs : null;
}

function readRun(row) {
  const result = row.result ?? {};
  const assertions = (Array.isArray(row.expectations) ? row.expectations : []).filter(
    (a) => a && "text" in a && typeof a.passed === "boolean",
  );
  let score = null;
  if (typeof result.passed === "number" && result.total > 0) score = result.passed / result.total;
  else if (assertions.length) score = mean(assertions.map((a) => Number(a.passed)));
  else if (result.total == null && typeof result.pass_rate === "number") score = result.pass_rate;
  if (score === null || !(score >= 0 && score <= 1)) return null;
  return { score, tokens: positive(result.tokens), seconds: positive(result.time_seconds) };
}

// Reads the benchmark.json of skill-creator. Throws an Error with a sentence to show.
export function readBenchmark(data) {
  if (!data || !Array.isArray(data.runs))
    throw new Error("This is not a benchmark.json of skill-creator: it has no list of runs.");
  const rows = data.runs
    .filter((row) => row && [...SKILL, ...BASELINE].includes(row.configuration))
    .map((row) => ({ row, run: readRun(row) }));
  const pick = (names) => {
    const there = names.filter((n) => rows.some(({ row, run }) => run && row.configuration === n));
    if (!there.length) throw new Error(`There is no graded run of ${names.join(" or ")}.`);
    if (there.length > 1)
      throw new Error(`There are runs of both ${there.join(" and ")}. The command line can choose.`);
    return there[0];
  };
  const skill = pick(SKILL);
  const baseline = pick(BASELINE);
  const all = new Map();
  let ungraded = 0;
  for (const { row, run } of rows) {
    const name = row.eval_name && row.eval_name !== row.eval_id ? `${row.eval_id ?? ""}: ${row.eval_name}` : `${row.eval_id ?? ""}`;
    if (!all.has(name)) all.set(name, [[], []]);
    if (run) all.get(name)[row.configuration === skill ? 1 : 0].push(run);
    else ungraded++;
  }
  const cases = new Map([...all].filter(([, [a, b]]) => a.length && b.length));
  if (!cases.size) throw new Error(`No test case has runs of both ${skill} and ${baseline}.`);
  return { skill, baseline, cases, ungraded, oneSided: [...all.keys()].filter((n) => !cases.has(n)) };
}

function change(cases, p) {
  return { before: mean(cases.map(([a]) => mean(a))), after: mean(cases.map(([, b]) => mean(b))), p };
}

function cost(cases, key) {
  const values = cases
    .map((sides) => sides.map((runs) => runs.map((r) => r[key]).filter((v) => v !== null)))
    .filter(([a, b]) => a.length && b.length);
  if (!values.length) return null;
  const scaled = values.map((sides) => {
    const middle = mean(sides.flat());
    return sides.map((side) => side.map((v) => v / middle));
  });
  return change(values, permutationTest(scaled));
}

export function judge({ cases }) {
  const sides = [...cases.values()];
  const scores = sides.map((side) => side.map((runs) => runs.map((r) => r.score)));
  const score = change(scores, permutationTest(scores));
  const verdict = score.p >= ALPHA ? "unsure" : score.after > score.before ? "helps" : "hurts";
  return {
    verdict,
    score,
    tokens: cost(sides, "tokens"),
    seconds: cost(sides, "seconds"),
    runsNeeded: verdict === "unsure" ? runsNeeded(scores) : null,
    deals: dealsByPoints(scores),
  };
}
