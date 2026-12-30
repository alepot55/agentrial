// Every test is a square that falls on the column of its result. The squares of a
// column stand in rows, more to a row as the tests grow, and past some thousands a
// column is one bar.

const FALL = 520;
const RUN = 2600;
const SETTLE = 380;
const SMALLEST = 2;

const still = matchMedia("(prefers-reduced-motion: reduce)");
const soft = (t) => 1 - (1 - t) ** 3;
const clamp = (t) => Math.min(1, Math.max(0, t));

export class Rain {
  // `place` gives { x(points), floor, top, bar } in CSS pixels, `onFrame` gets the landed
  // tests and the last one that left
  constructor(canvas, place, onFrame) {
    this.canvas = canvas;
    this.place = place;
    this.onFrame = onFrame;
    this.squares = [];
    this.counts = new Map();
    this.layout = null;
    this.frame = 0;
  }

  // Tests that leave one after the other: the first slowly, to be followed one by one
  add(tests) {
    const now = performance.now();
    tests.forEach((test, i) => {
      const index = this.counts.get(test.column) ?? 0;
      this.counts.set(test.column, index + 1);
      this.squares.push({ ...test, index, leaves: now + (tests.length > 1 ? RUN * (i / tests.length) ** 0.6 : 0) });
    });
    this.arrange(now);
    this.start();
  }

  resize() {
    this.layout = null;
    this.arrange(performance.now());
    this.start();
  }

  // The fewest squares to a row that keep the tallest column inside the figure
  arrange(now) {
    const { floor, top, bar } = this.place();
    const tallest = Math.max(1, ...this.counts.values());
    let row = 1;
    while (Math.ceil(tallest / row) * Math.floor(bar / row) > floor - top && bar / row >= SMALLEST) row++;
    const size = Math.floor(bar / row);
    const next = size < SMALLEST ? { bars: true, tallest } : { row, size };
    if (JSON.stringify(next) === JSON.stringify(this.layout?.to)) return;
    this.layout = { from: this.layout?.to ?? next, to: next, since: now };
  }

  start() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame((now) => this.draw(now));
  }

  draw(now) {
    const { x, floor, top, bar, width, height } = this.place();
    const ratio = devicePixelRatio || 1;
    const { canvas } = this;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    const pen = canvas.getContext("2d");
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    pen.clearRect(0, 0, width, height);
    const style = getComputedStyle(canvas);
    const colours = { rest: style.getPropertyValue("--light"), lucky: style.getPropertyValue("--area") };

    const { from, to, since } = this.layout;
    const settled = still.matches ? 1 : clamp((now - since) / SETTLE);
    const squares = !to.bars && !from.bars;
    const spot = ({ row, size }, { column, index }) => ({
      left: Math.round(x(column) - (row * size) / 2) + (index % row) * size,
      up: floor - (Math.floor(index / row) + 1) * size,
      size,
    });

    const landed = { all: 0, better: 0, helpful: 0 };
    const piles = new Map();
    let last = null;
    let moving = settled < 1;
    for (const square of this.squares) {
      const since = now - square.leaves;
      if (since < 0) {
        moving = true;
        continue;
      }
      last = square;
      const t = clamp(since / FALL);
      if (t < 1) moving = true;
      else {
        landed.all++;
        landed.better += square.better;
        landed.helpful += square.helpful;
      }
      if (!squares) {
        const pile = piles.get(square.column) ?? { rest: 0, lucky: 0 };
        pile[square.better ? "lucky" : "rest"] += soft(t);
        piles.set(square.column, pile);
        continue;
      }
      const a = spot(from, square);
      const b = spot(to, square);
      const mix = (key) => a[key] + (b[key] - a[key]) * soft(settled);
      const size = mix("size");
      // A stone falls faster and faster. Who asked for less motion sees it come to light in its place
      const fallen = still.matches ? 1 : t * t;
      pen.globalAlpha = still.matches ? t : clamp(t * 6);
      pen.fillStyle = square.better ? colours.lucky : colours.rest;
      const gap = size >= 6 ? 1.5 : size >= 3 ? 1 : 0;
      pen.fillRect(mix("left") + gap / 2, -size + (mix("up") + size) * fallen + gap / 2, size - gap, size - gap);
    }
    pen.globalAlpha = 1;
    if (!squares) {
      const most = Math.max(...[...piles.values()].map((p) => p.rest + p.lucky), 1);
      for (const [column, { rest, lucky }] of piles) {
        const tall = (count) => (count / most) * (floor - top);
        pen.fillStyle = colours.rest;
        pen.fillRect(x(column) - bar / 2, floor - tall(rest + lucky), bar, tall(rest));
        pen.fillStyle = colours.lucky;
        pen.fillRect(x(column) - bar / 2, floor - tall(lucky), bar, tall(lucky));
      }
    }
    this.onFrame(landed, last, !moving);
    if (moving) this.start();
  }
}
