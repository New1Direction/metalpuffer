// Smoke-test the repository script on a real offline report. No port or DOM package needed.
import { strict as assert } from "node:assert";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const html = readFileSync(process.argv[2], "utf8");
const nodes = new Map();
for (const match of html.matchAll(/ id="([^"]+)"/g)) {
    assert(!nodes.has(match[1]), "duplicate HTML id");
    nodes.set(match[1], {
        textContent: "", innerHTML: "", value: "", hidden: false, disabled: false,
        style: {}, addEventListener() {}, querySelector() { return null; },
    });
}
const document = {
    getElementById(id) {
        assert(nodes.has(id), "missing #" + id);
        return nodes.get(id);
    },
    querySelectorAll() { return []; },
};
const records = html.match(/<script id="records" type="application\/json">([\s\S]+?)<\/script>/)[1];
const data = JSON.parse(records);
assert.equal(data.csrf, null);
nodes.get("records").textContent = records;
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
runInNewContext(source, { document }, { timeout: 2500 });
for (const key of ["pause", "resume", "stop"]) assert.equal(nodes.get(key).disabled, true);
const view = data.view;
assert.equal(nodes.get("state").textContent.toLowerCase(), view.state);
assert(!nodes.get("metrics").innerHTML.includes("NaN"));
if (view.diagnostics?.archive) {
    assert.equal(view.agents.credited, 0);
    assert.equal(nodes.get("timer").textContent, "Not started");
    for (const key of ["quality", "latency"]) {
        const chart = nodes.get(key).innerHTML;
        assert(!chart.includes("NaN"));
        assert.equal([...chart.matchAll(/<circle /g)].length, view.diagnostics.archive.rows.length);
    }
    assert(nodes.get("metrics").innerHTML.includes("Published median"));
    assert(nodes.get("knowledge").innerHTML.includes("CPU replay"));
    assert(nodes.get("banner").textContent.includes("read-only"));
    if (view.diagnostics.scorer?.pairs) {
        const scorer = view.diagnostics.scorer;
        assert.equal(nodes.get("scorers").hidden, false);
        assert.equal((nodes.get("scoreBars").innerHTML.match(/class="pair"/g) || []).length, scorer.pairs.length);
        assert(!nodes.get("scoreBars").innerHTML.includes("NaN"));
        assert(nodes.get("matchedStats").textContent.includes("CPU only"));
        if (scorer.profiles_complete) {
            assert.equal(nodes.get("profilePanel").hidden, false);
            assert(nodes.get("queueTimes").innerHTML.includes("Game simulation"));
        }
    }
}
console.log("PASS saved dashboard", view.state, "agents", view.agents.credited,
    "history", view.diagnostics?.archive?.rows?.length ?? 0, "read-only controls");
