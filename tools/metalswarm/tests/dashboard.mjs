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
        style: {}, listeners: {}, addEventListener(name,cb) { this.listeners[name]=cb; }, querySelector() { return null; },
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
    if (view.diagnostics.all_arms) {
        assert.equal(view.diagnostics.all_arms.fully_verified_exports,70);
        assert.equal(view.diagnostics.all_arms.training_launches,0);
        assert(nodes.get("knowledge").innerHTML.includes("Published study"));
    }
    if (view.diagnostics.historical_gates) {
        assert.equal(view.diagnostics.historical_gates.live_metal_runs,0);
        assert(nodes.get("knowledge").innerHTML.includes("Historical parity"));
    }
    assert(nodes.get("banner").textContent.includes("read-only"));
    if (view.diagnostics.additional) {
        const extra = view.diagnostics.additional;
        assert.equal(extra.eligible, false);
        assert.equal(extra.verified_exports, 330);
        assert.equal(extra.policies, 200);
        assert.equal(nodes.get("exportPanel").hidden, false);
        assert.equal((nodes.get("lengthMap").innerHTML.match(/<circle /g) || []).length, extra.policies);
        assert(nodes.get("weakPolicy").textContent.includes("266002"));
        assert(nodes.get("queueWidth").textContent.includes("live lanes"));
        assert.equal(extra.occupancy.all_policies.live_decisions,extra.unique_decisions);
        assert.equal(extra.occupancy.by_budget.find(b=>b.rollouts===172).policies,170);
        assert(!nodes.get("lengthMap").innerHTML.includes("NaN"));
        for (const [choice, n] of [["short",30],["172",170],["confirm",30]]) {
            nodes.get("exportFilter").value = choice;
            nodes.get("exportFilter").listeners.change();
            assert.equal((nodes.get("lengthMap").innerHTML.match(/<circle /g) || []).length, n);
        }
    }
    if (view.diagnostics.worksheet) {
        assert.equal(view.diagnostics.worksheet.campaign_credit,0);
        assert(nodes.get("inference").innerHTML.includes("Evidence tasks"));
    }
    if (view.diagnostics.fusion) {
        assert.equal(view.diagnostics.fusion.agent_credit,0);
        assert.equal(view.diagnostics.fusion.timed,false);
        assert(nodes.get("knowledge").innerHTML.includes("NEON schedules"));
    }
    if (view.diagnostics.repair) {
        const {repair, withdrawal} = view.diagnostics;
        assert.equal(withdrawal.eligible, false);
        assert.equal(repair.training_launches, 0);
        assert.equal(repair.repaired_replays, 400);
        assert.equal(repair.distinct_policies, 270);
        assert.equal(repair.mismatches_vs_frozen, 0);
        assert.equal(nodes.get("correction").hidden, false);
        assert(nodes.get("withdrawal").textContent.includes("disqualified"));
        assert(!nodes.get("correctedStatus").textContent.includes("NaN"));
        assert.equal(nodes.get("progressLine").style.width,"100%");
        assert.equal((nodes.get("differences").innerHTML.match(/<tr>/g)||[]).length-1,
            withdrawal.differing_episode_records);
        assert(nodes.get("differences").innerHTML.includes("14505 → 15093"));
        assert(nodes.get("differences").innerHTML.includes("24088 → 23977"));
        assert(nodes.get("differences").innerHTML.includes("787 → 864"));
    }
    if (view.diagnostics.comparison) {
        for (const [key,data] of Object.entries(view.diagnostics.comparison)) {
            assert.equal(data.eligible,false);
            assert.equal(data.timed,32);
            assert.equal(data.rows.length,8);
            assert(nodes.get("knowledge").innerHTML.includes(key==="width"?"Batch width":"Joint effects"));
        }
    }
    if (view.diagnostics.clocks) {
        assert.equal(view.diagnostics.clocks.clocks,156);
        assert(nodes.get("knowledge").innerHTML.includes("99 / 156 clear on first two samples"));
        assert.equal(view.diagnostics.clocks.ordered_mismatches,0);
        assert.equal(view.diagnostics.handoff_files,11);
        assert(nodes.get("knowledge").innerHTML.includes("156 CPU clocks"));
        assert.equal(nodes.get("effectPanel").hidden,false);
        assert.equal(nodes.get("refillPanel").hidden,false);
        assert(nodes.get("refillNote").textContent.includes("49,876,708"));
        assert(nodes.get("refillPlot").innerHTML.includes("13.14% unused"));
        const menu=nodes.get("effectChoice");
        for(const [key,n,label] of [["mechanisms",4,"26.71 ms"],["width",3,"-0.43 ms"],["joint",4,"-44.56 ms"]]){
            menu.value=key;
            menu.listeners.change();
            const plot=nodes.get("effects").innerHTML;
            assert(!/NaN|Infinity|undefined/.test(plot));
            assert.equal((plot.match(/class="axis"/g)||[]).length,n);
            assert(plot.includes(label));
            if(key==="width")assert.equal((plot.match(/class="effect inconclusive"/g)||[]).length,3);
            const rows=nodes.get("effectTable").innerHTML;
            assert.equal((rows.match(/<tr>/g)||[]).length,9);
            if(key==="joint")assert(rows.includes("1,469.967") && rows.includes("597.717"));
        }
    }
    if (view.diagnostics.scorer?.pairs) {
        assert.equal(view.diagnostics.scorer.physics, "frozen object");
        const scorer = view.diagnostics.scorer;
        assert.equal(nodes.get("scorers").hidden, false);
        assert(nodes.get("matchCount").textContent.includes(scorer.faster+" / "+scorer.completed_pairs));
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
