import { Rain } from "./rain.mjs";
import { permutationTest } from "./verdict.mjs";

const $ = (id) => document.getElementById(id);
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const percent = (x) => `${Math.round(x * 100)}%`;
const signed = (x) => (Math.round(x) > 0 ? "+" : "") + (Math.round(x) || 0);
const pValue = (p) => (p < 0.001 ? "p below 0.001" : `p ${p.toFixed(3)}`);
const night = matchMedia("(prefers-color-scheme: dark)");
// The strong grey of the columns, as the reader sees it
const strong = () => (night.matches ? "white" : "black");
const plural = (n, one, many) => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function shape(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

// The axis of a figure in points, and where things stand on it
function axis(svg, edge, top) {
  const width = Math.max(260, Math.round(svg.getBoundingClientRect().width) || 700);
  const height = width < 500 ? 240 : 300;
  const floor = height - 46;
  const x = (points) => width / 2 + (points / edge) * (width / 2 - 12);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const nodes = [shape("line", { x1: 0, x2: width, y1: floor + 0.5, y2: floor + 0.5 })];
  const step = [5, 10, 20, 25, 50].find((s) => (2 * edge) / s <= (width < 500 ? 7 : 10)) ?? 50;
  for (let at = -Math.floor(edge / step) * step; at <= edge; at += step)
    nodes.push(shape("text", { x: x(at), y: floor + 19, "text-anchor": "middle" }, signed(at)));
  nodes.push(shape("text", { x: 0, y: height - 4 }, "Worse with the skill"));
  nodes.push(shape("text", { x: width, y: height - 4, "text-anchor": "end" }, "Better, in points"));
  svg.replaceChildren(...nodes);
  return { width, height, top, floor, x };
}

// Columns of { points, value, lucky }, where `lucky` is the dark part, and a line at `mine`
function drawColumns(svg, columns, { edge, mine, label }) {
  const { width, top, floor, x } = axis(svg, edge, 34);
  const sorted = [...columns].sort((a, b) => a.points - b.points);
  const gaps = sorted.slice(1).map((c, i) => x(c.points) - x(sorted[i].points));
  const bar = Math.max(1.5, Math.min(46, (Math.min(...gaps, 60) || 46) * 0.82));
  const most = Math.max(...columns.map((c) => c.value));
  svg.setAttribute("aria-label", label);
  for (const { points, value, lucky } of sorted) {
    const tall = (part) => (part / most) * (floor - top);
    svg.append(
      shape("rect", { class: "rest", x: x(points) - bar / 2, width: bar, y: floor - tall(value), height: tall(value) }),
      shape("rect", { class: "lucky", x: x(points) - bar / 2, width: bar, y: floor - tall(lucky), height: tall(lucky) }),
    );
  }
  const at = x(mine);
  const side = at > width - 90 ? "end" : at < 90 ? "start" : "middle";
  svg.append(
    shape("line", { class: "mine", x1: at, x2: at, y1: 22, y2: floor }),
    shape("text", { class: "mine", x: at, y: 14, "text-anchor": side }, `This test, ${signed(mine)}`),
  );
}

// A skill that does nothing

const pools = await (await fetch("runs.json")).json();

function pick(list, count) {
  const left = [...list];
  return Array.from({ length: count }, () => left.splice(Math.floor(Math.random() * left.length), 1)[0]);
}

function testOnce() {
  const pool = pools[Math.floor(Math.random() * pools.length)];
  const cases = pick(Object.keys(pool.tasks), 3).map((name) => {
    const draw = () => Array.from({ length: 3 }, () => pool.tasks[name][Math.floor(Math.random() * 3)]);
    return { name, sides: [draw(), draw()] };
  });
  const points = 100 * mean(cases.map(({ sides: [a, b] }) => mean(b) - mean(a)));
  return {
    cases,
    points,
    // One run of the nine is 11 points: a column for each
    column: Math.round(points / (100 / 9)) * (100 / 9),
    better: points >= 10 - 1e-9,
    helpful: points > 0 && permutationTest(cases.map((c) => c.sides)) < 0.05,
  };
}

function squares(scores) {
  const row = element("div", undefined, "squares");
  row.setAttribute("role", "img");
  row.setAttribute("aria-label", scores.map(percent).join(", "));
  for (const score of scores) {
    const svg = shape("svg", { class: "square", viewBox: "0 0 1 1", "aria-hidden": "true" });
    svg.append(
      shape("rect", { class: "miss", width: 1, height: 1 }),
      shape("rect", { class: "pass", width: 1, height: score, y: 1 - score }),
    );
    row.append(svg);
  }
  return row;
}

function showTest({ cases, points }) {
  $("points").textContent = `${signed(points)} points`;
  const cells = [element("span", "Passed in green", "note"), element("span", "Without", "note"), element("span", "With", "note")];
  for (const { name, sides } of cases) cells.push(element("span", name, "name"), ...sides.map(squares));
  $("runs").replaceChildren(...cells);
}

function tally({ all, better, helpful }) {
  if (!all) return "";
  return (
    `${plural(all, "test", "tests")}. In ${strong()}, at least 10 points better: ${better}, or ${percent(better / all)}. ` +
    `Called helpful by agentrial: ${helpful}.`
  );
}

// Wide enough for the luckiest test so far
let edge = 72;
let stage;
function drawStage() {
  const { x, ...rest } = axis($("tests"), edge, 8);
  stage = { ...rest, x, bar: Math.floor(Math.min(46, (x(100 / 9) - x(0)) * 0.86)) };
}

let shown = null;
let shownAt = 0;
const rain = new Rain($("rain"), () => stage, (landed, last, done) => {
  $("tally").textContent = tally(landed) || "\u00a0";
  // In a run of many a test stays up long enough to be read as one
  const now = performance.now();
  if (last && last !== shown && (done || now - shownAt > 140)) {
    showTest(last);
    shown = last;
    shownAt = now;
  }
  if (done) {
    $("tests").setAttribute("aria-label", `A skill that does nothing, by how much better it looked. ${tally(landed)}`);
    $("said").textContent = tally(landed);
  }
});

function test(count) {
  const added = Array.from({ length: count }, testOnce);
  const widest = Math.max(edge, ...added.map((t) => Math.abs(t.points) + 6));
  if (widest > edge) {
    edge = widest;
    drawStage();
  }
  rain.add(added);
}
drawStage();
$("once").addEventListener("click", () => test(1));
$("many").addEventListener("click", () => test(100));
test(100);

// A skill of the reader

const result = $("result");
let worker = null;
let redraw = () => {};

function advice({ score, runsNeeded }) {
  if (runsNeeded)
    return `If the difference is real, about ${runsNeeded} runs of each case on each side would show it. More cases do the same.`;
  if (score.after === score.before) return "Harder cases can tell more than more runs.";
  return "A difference this small would take more than 100 runs of each case. Harder cases can tell more.";
}

function costLine(name, unit, { before, after, p }) {
  const number = (x) => Math.round(x).toLocaleString("en") + unit;
  const luck = p < 0.05 ? pValue(p) : `${pValue(p)}, can be luck`;
  return `${name} per run: ${number(before)} to ${number(after)} (${signed((after / before - 1) * 100)}%, ${luck})`;
}

function table({ cases, baseline }) {
  const old = baseline === "old_skill";
  const grid = element("table");
  const head = grid.createTHead().insertRow();
  for (const name of ["Test case", old ? "Old skill" : "Without", old ? "New skill" : "With"]) {
    const cell = element("th", name);
    cell.scope = "col";
    head.append(cell);
  }
  const body = grid.createTBody();
  for (const [name, sides] of cases) {
    const cell = element("th", name);
    cell.scope = "row";
    body.insertRow().append(cell, ...sides.map((runs) => element("td", runs.map((r) => percent(r.score)).join("  "))));
  }
  const wide = element("div", undefined, "wide");
  wide.append(grid);
  return wide;
}

function dealsFigure({ deals, score }) {
  const figure = element("figure");
  const svg = shape("svg", { class: "chart", role: "img" });
  const ways = deals.ways <= 1e6 ? `all ${deals.ways.toLocaleString("en")} ways` : "every way";
  const often = score.p < 0.01 ? "less than 1%" : percent(score.p);
  const caption = `The runs of each case dealt to the two sides in ${ways}. In ${often} of them, in ${strong()}, the difference is at least as large as this one, up or down.`;
  figure.append(svg, element("figcaption", caption));
  const columns = deals.columns.map(({ points, share, far }) => ({ points, value: share, lucky: far }));
  const edge = Math.max(10, ...columns.map((c) => Math.abs(c.points))) * 1.05;
  redraw = () => drawColumns(svg, columns, { edge, mine: deals.seen, label: caption });
  return figure;
}

function render({ results, effect, error }, name) {
  redraw = () => {};
  if (error) return result.replaceChildren(element("p", name, "note label"), element("p", error, "verdict"));
  const { verdict, score, tokens, seconds, deals } = effect;
  const title = { helps: "The skill helps", hurts: "The skill makes it worse", unsure: "Cannot tell yet" };
  const change = `${percent(score.before)} to ${percent(score.after)} of the assertions passed: ${signed((score.after - score.before) * 100)} points, ${pValue(score.p)}.`;
  const nodes = [element("p", name, "note label"), element("p", title[verdict], `verdict ${verdict}`), element("p", change)];
  if (verdict === "unsure") nodes.push(element("p", advice(effect)));
  if (deals && deals.columns.length > 1) nodes.push(dealsFigure(effect));
  nodes.push(table(results));
  if (tokens) nodes.push(element("p", costLine("Tokens", "", tokens)));
  if (seconds) nodes.push(element("p", costLine("Time", "s", seconds)));
  if (results.oneSided.length)
    nodes.push(element("p", `Left out, with runs on one side only: ${results.oneSided.join(", ")}`, "note"));
  if (results.ungraded) nodes.push(element("p", `Left out, not graded: ${plural(results.ungraded, "run", "runs")}`, "note"));
  result.replaceChildren(...nodes);
  redraw();
}

function judge(text, name) {
  worker?.terminate();
  worker = new Worker("worker.mjs", { type: "module" });
  worker.onmessage = ({ data }) => render(data, name);
  worker.onerror = () => render({ error: "This browser cannot run the test" }, name);
  // Said only if it takes long, so that a quick answer does not flash
  const slow = setTimeout(() => result.replaceChildren(element("p", name, "note"), element("p", "Counting", "verdict")), 300);
  worker.addEventListener("message", () => clearTimeout(slow));
  worker.addEventListener("error", () => clearTimeout(slow));
  worker.postMessage(text);
}

async function judgeFile(file) {
  if (!file) return;
  judge(await file.text(), file.name);
  $("example").hidden = false;
  result.scrollIntoView({ block: "nearest" });
}

async function showExample() {
  judge(await (await fetch("example.json")).text(), "An example, with made-up scores");
  $("example").hidden = true;
}

const drop = $("drop");
const input = drop.querySelector("input");
input.addEventListener("change", () => {
  judgeFile(input.files[0]);
  input.value = "";
});
$("example").addEventListener("click", showExample);
// Anywhere on the page: a file dropped beside the box would replace the page
for (const type of ["dragover", "dragleave", "drop"])
  addEventListener(type, (event) => {
    event.preventDefault();
    drop.classList.toggle("over", type === "dragover");
    if (type === "drop") judgeFile(event.dataTransfer.files[0]);
  });
showExample();

night.addEventListener("change", () => rain.start());

let width = innerWidth;
addEventListener("resize", () => {
  if (innerWidth === width) return;
  width = innerWidth;
  drawStage();
  rain.resize();
  redraw();
});
