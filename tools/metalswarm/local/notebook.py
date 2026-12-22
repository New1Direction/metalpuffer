"""Natural completion format for the on-device base model."""

import json

from ..common import canonical


def completion_prompt(context, task, evidence):
    """A short notebook prefix for local base decoders. All decisions and estimates must be generated."""
    examples = {
        "analysis": (
            "Renderer. Generating the same triangle lists for two passes takes a median of 32.1 ms.",
            dict(
                observation="Triangle preparation costs 32.1 ms.",
                hypothesis="Reuse the first pass index list to eliminate duplicate mesh traversal.",
                risk="The camera can change geometry between passes.",
                falsifier="Compare both passes with a moving camera. Drop the change if any depth value differs or median preparation cost stays flat.",
                saving_ms=10,
            ),
            "Choose one recorded median time, explain a concrete change in code that could reduce it, identify a failure mode, and describe the experiment that would disprove it. Estimate fewer milliseconds than that time.",
            '{"observation":"The median ',
        ),
        "proposal": (
            "Renderer. Temporary geometry allocation stalls the pipeline. The only available edits are tile_size and scratch_kb.",
            dict(
                hypothesis="Use larger per-tile arenas to eliminate repeated allocations during clipping.",
                risk="A larger arena may evict textures from cache.",
                falsifier="Check pixel bytes and paired draw time while counting allocations. Discard if allocation count does not fall.",
                saving_ms=6,
                parents=[],
                edits={"scratch_kb": 128},
            ),
            "Propose a single executable change. Use only the supplied settings. The edits object maps keys to new values. For a new idea use an empty parents array. Use one or two accepted experiment IDs for inheritance. Forecast a numeric saving in ms.",
            '{"hypothesis":"',
        ),
        "integration": (
            "Renderer. An author proposes removing the second shadow pass when no geometry moves.",
            dict(
                decision="build",
                reason="The condition is testable with a static scene, but moving lights may change shadows.",
                test="Run a scene with a moving light. Compare color and depth against the two-pass version before testing speed.",
            ),
            "Independently decide whether to build or reject this patch. Give a concrete reason and a test that can falsify the claim. An edit that cannot produce the required output fails.",
            '{"decision":"',
        ),
        "review": (
            "Renderer. After an isolated rebuild, all pixel hashes match. Median draw cost falls and its paired lower bound for the saving is 1.8 ms.",
            dict(
                decision="accept",
                reason="Recompilation preserved exactly the same images and the lower bound favors the patch.",
                next_test="Disable tile batching alone and compare paired draw costs to isolate its contribution.",
            ),
            "Review the evidence independently. Choose accept, reject or inconclusive. Require a strictly positive lower confidence bound on paired savings, exact audits, an independent rebuild and preserved learning. Explain which evidence matters and specify the next test.",
            '{"decision":"',
        ),
    }
    case, example, request, prefix = examples[task]
    history = dict(
        experiments=context["newest"],
        notes=context["memory"],
        incumbent=context["incumbent"],
        historical=context.get("historical_only", []),
    )
    if task == "proposal":
        request += " The packed scorer dynamically refills finished games, uses a sparse encoder and returns only action logits."
        if evidence.get("bottleneck"):
            request += " This comparison requires scorer set to packed. Keep the trainer unchanged."
    contract = context["contract"]
    metrics = " | ".join(
        f"{k.replace('_ms', '').replace('_', ' ')} {v:.2f} ms"
        for k, v in context["measurements"].items()
        if k.endswith("_ms")
    )
    prefix_text = (
        "Performance investigation notebook. Each case is followed by one short JSON entry. "
        "Write original technical explanations specific to the case. Never copy another entry. Do not invent measured facts.\n"
        "Example case. "
        + case
        + "\nEntry: "
        + json.dumps(example, ensure_ascii=True, separators=(",", ":"))
        + "\n\n"
        "Current case. Apple M4, upstream Breakout. Train from random weights and finish CPU scoring within 500 ms. "
        f"Play {contract['episodes']} stochastic games, one per lane. Score at least {contract['pass_mean']} with zero loss of strength. "
        "The CPU queue assigns 256 groups of four games to ten workers. Each group runs all four slots until its last game completes. "
        "Preserve global lane IDs, resets, observations, rewards, logits, actions, RNG and every ordered game record. "
        "Include trainer startup, learning, export, scoring, compression, writing and hashing. No cached results or warmup. The independent audit is separate.\n"
        f"{context['policy']}\nOwner {context['id']}. {context['job']}.\n"
        f"Recorded medians. {metrics}.\n"
    )
    if any(history.values()):
        prefix_text += "Recent work. " + canonical(history)[:2000] + "\n"
    if evidence:
        prefix_text += "Evidence and available settings. " + canonical(evidence)[:3700] + "\n"
    return prefix_text + request + "\nEntry: ", prefix
