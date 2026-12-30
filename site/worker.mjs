import { judge, readBenchmark } from "./verdict.mjs";

onmessage = ({ data }) => {
  try {
    const results = readBenchmark(JSON.parse(data));
    postMessage({ results, effect: judge(results) });
  } catch (e) {
    postMessage({ error: e instanceof SyntaxError ? "This file is not JSON." : e.message });
  }
};
