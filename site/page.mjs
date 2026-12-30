const drop = document.getElementById("drop");
const input = drop.querySelector("input");
const result = document.getElementById("result");
let worker = null;

const percent = (x) => `${Math.round(x * 100)}%`;
const signed = (x) => (x > 0 ? "+" : "") + Math.round(x);
const pValue = (p) => (p < 0.001 ? "p <0.001" : `p ${p.toFixed(3)}`);

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function show(...nodes) {
  result.replaceChildren(...nodes);
  result.hidden = false;
}

function advice({ score, runsNeeded }) {
  const often = `A skill that does nothing moves the score this much, up or down, ${percent(score.p)} of the time.`;
  if (runsNeeded)
    return `${often} If it is real, about ${runsNeeded} runs of each case on each side would show it. More cases do the same.`;
  if (score.after === score.before) return `${often} Harder cases can tell more than more runs.`;
  return `${often} A difference this small would take more than 100 runs of each case. Harder cases can tell more.`;
}

function costLine(name, unit, { before, after, p }) {
  const number = (x) => Math.round(x).toLocaleString("en") + unit;
  const noise = p < 0.05 ? "" : ", within noise";
  return `${name} per run: ${number(before)} to ${number(after)} (${signed((after / before - 1) * 100)}%, ${pValue(p)}${noise})`;
}

function table({ cases, baseline }) {
  const old = baseline === "old_skill";
  const grid = element("table");
  const head = grid.createTHead().insertRow();
  for (const name of ["Test case", old ? "Old" : "Without", old ? "New" : "With"]) {
    const cell = element("th", name);
    cell.scope = "col";
    head.append(cell);
  }
  const body = grid.createTBody();
  for (const [name, sides] of cases) {
    const row = body.insertRow();
    const cell = element("th", name);
    cell.scope = "row";
    row.append(cell, ...sides.map((runs) => element("td", runs.map((r) => percent(r.score)).join("  "))));
  }
  const wide = element("div", undefined, "wide");
  wide.append(grid);
  return wide;
}

function render({ results, effect, error }) {
  if (error) return show(element("p", error, "error"));
  const { verdict, score, tokens, seconds } = effect;
  const title = { helps: "The skill helps", hurts: "The skill makes it worse", unsure: "Cannot tell yet" };
  const nodes = [
    element("h2", title[verdict], verdict),
    element(
      "p",
      `Assertions passed: ${percent(score.before)} to ${percent(score.after)} (${signed((score.after - score.before) * 100)} points, ${pValue(score.p)})`,
    ),
  ];
  if (verdict === "unsure") nodes.push(element("p", advice(effect)));
  if (tokens) nodes.push(element("p", costLine("Tokens", "", tokens)));
  if (seconds) nodes.push(element("p", costLine("Time", "s", seconds)));
  nodes.push(table(results));
  if (results.oneSided.length)
    nodes.push(element("p", `Left out, with runs on one side only: ${results.oneSided.join(", ")}`, "soft"));
  if (results.ungraded) nodes.push(element("p", `Left out, not graded: ${results.ungraded} runs`, "soft"));
  show(...nodes);
}

function judge(text) {
  worker?.terminate();
  worker = new Worker("worker.mjs", { type: "module" });
  worker.onmessage = ({ data }) => render(data);
  worker.onerror = () => render({ error: "This browser cannot run the test. The command line can." });
  show(element("p", "Counting…", "soft"));
  worker.postMessage(text);
}

input.addEventListener("change", async () => {
  if (input.files[0]) judge(await input.files[0].text());
  input.value = "";
});
document.getElementById("example").addEventListener("click", async () => {
  judge(await (await fetch("example.json")).text());
});
for (const type of ["dragover", "dragleave", "drop"])
  drop.addEventListener(type, async (event) => {
    event.preventDefault();
    drop.classList.toggle("over", type === "dragover");
    if (type === "drop" && event.dataTransfer.files[0]) judge(await event.dataTransfer.files[0].text());
  });
