"""Optional field-by-field diagnostic for the local met4L base decoder.

Only field names and questions are fixed. Every free-form answer, label,
forecast and edit comes from the decoder. The complete sampled token stream
and its field boundaries are kept in the local journal for inspection.
"""

from __future__ import annotations

import math
import random
import re
import time

from ..common import canonical, require, strict_loads
from ..models import LocalModel

QUESTIONS = {
    "observation": ("Which expensive phase stands out? Cite its archived median in milliseconds.", 42),
    "hypothesis": ("What specific code change would reduce this cost, and why would it work?", 62),
    "risk": ("Which correctness bug could this change introduce?", 44),
    "falsifier": ("What exact experiment and result would disprove your prediction?", 60),
    "saving_ms": ("How many milliseconds would you expect to save? Answer with a number in ms.", 12),
    "edits": (
        "Write only a JSON object of changed settings in the provided CPU scope. Omit unchanged keys.",
        54,
    ),
    "reason": (
        "What does the reported evidence imply about this proposal? Support your answer with a reported number.",
        68,
    ),
    "test": ("What independent test could expose the failure mode?", 60),
    "next_test": (
        "What independent follow-up experiment would resolve the most important uncertainty?",
        60,
    ),
    "decision": ("Give the ruling as a single word from the allowed list.", 10),
}

ORDER = {
    "analysis": ("observation", "hypothesis", "risk", "falsifier", "saving_ms"),
    "proposal": ("hypothesis", "edits", "risk", "falsifier", "saving_ms"),
    "integration": ("reason", "test", "decision"),
    "review": ("reason", "next_test", "decision"),
}


def questionnaire(context, task, evidence):
    times = ", ".join(
        k.replace("_ms", "").replace("_", " ") + " " + str(round(v, 3))
        for k, v in context["measurements"].items()
        if k.endswith("_ms") and k != "audit_ms"
    )
    work = {
        "analysis": "Identify a bottleneck and propose a testable mechanism.",
        "proposal": "Choose a change to the CPU game evaluator. The original queue loads the policy for each group. "
        "The available packed scorer can reuse it and refill idle slots. No parent experiment is available.",
        "integration": "Decide whether this attempted change is eligible for further builds. Missing outputs are disqualifying.",
        "review": "Independently review the result. Acceptance requires a strictly positive lower confidence bound "
        "for saved time, no loss of strength, identical ordered CPU checks and replication. "
        "Absent evidence cannot establish either a benefit or a loss.",
    }[task]
    case = (
        "Interview with a systems engineer investigating the archived Breakout results on an Apple M4.\n"
        "Give one concise answer per question, using only the evidence below.\n"
        "Every trial starts from random weights. The CPU evaluator plays 1024 stochastic games on ten workers. "
        "Each of the 256 groups of four slots waits until the last remaining game ends. "
        "Preserve all rewards, steps, randomness, recurrent states, actions and ordered records. "
        "No cached outputs or shorter games. Include compression, writing and hashing. "
        "The separate independent audit is outside this clock.\n"
        f"Archived medians in ms. {times}.\n"
        f"Case data. {canonical(evidence)}\n"
        f"Assignment. {work}"
    )
    qs = []
    for field in ORDER[task]:
        question, cap = QUESTIONS[field]
        if field == "decision":
            question += " Allowed rulings are " + (
                "build or reject." if task == "integration" else "accept, reject or inconclusive."
            )
        qs.append(dict(field=field, ask="\n\nInterviewer: " + question + "\nEngineer:", limit=cap))
    return canonical(dict(case=case, task=task, questions=qs))


def answer(field, text):
    """Type-check the emitted field without filling in missing or incorrect answers."""
    text = text.strip()
    if field == "decision" and re.fullmatch("[a-zA-Z]+[.]?", text):
        return text.rstrip(".").lower()
    if field == "saving_ms":
        value = re.fullmatch(
            r"([+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))\s*(?:ms|milliseconds)?\.?", text, re.I
        )
        if value and math.isfinite(float(value[1])):
            return float(value[1])
    if field == "edits":
        try:
            return strict_loads(text)
        except ValueError:
            pass
    return text


class Interview(LocalModel):
    def generate(self, prompt, *, seed, until, limit=512, heartbeat=None, prefix=""):
        require(
            self.kind == "met4l" and not prefix and len(prompt.encode()) <= 8192,
            "interview is a met4L diagnostic",
        )
        plan = strict_loads(prompt)
        self.start(until, heartbeat)
        rng = random.Random(seed)
        responses = {}
        transcript = []
        consumed = generated = traffic = prefill_bytes = inputs = 0
        t0 = time.monotonic()
        prefill = None
        pending = []
        for index, q in enumerate(plan["questions"]):
            field = q["field"]
            text = (plan["case"] if index == 0 else "") + q["ask"]
            new_input = self.codec({"prompt": text}, until)[int(index != 0) :]
            inputs += len(new_input)
            batch = pending + new_input
            pending = []
            ids = []
            utterance = ""
            stop = "limit"
            for step in range(q["limit"]):
                reset = not index and not step
                require(
                    batch and len(batch) <= 2560 and consumed + len(batch) <= 3072 and generated < limit,
                    "interview context exhausted",
                )
                self.model.send((f"{int(reset)} {len(batch)} " + " ".join(map(str, batch)) + "\n").encode())
                row = self.model.receive(until, beat=heartbeat).split()
                require(len(row) == 65, "incomplete interview logits")
                consumed += len(batch)
                traffic += int(row[0])
                if reset:
                    prefill = time.monotonic() - t0
                    prefill_bytes = int(row[0])
                choices = list(map(int, row[1::2]))
                logits = list(map(float, row[2::2]))
                require(all(math.isfinite(x) for x in logits), "nonfinite interview logits")
                token = rng.choices(choices, weights=[math.exp((x - logits[0]) / 0.44) for x in logits])[0]
                generated += 1
                ids.append(token)
                if heartbeat:
                    heartbeat()
                if token == 100001:
                    stop = "eos"
                    break
                utterance = self.codec({"ids": ids}, until)
                if "\n" in utterance:
                    stop = "line"
                    break
                if len(ids) >= 24 and ids[-12:] == ids[-24:-12]:
                    stop = "repetition"
                    break
                batch = [token]
                if step == q["limit"] - 1:
                    pending = [token]
            line = utterance.partition("\n")[0]
            # If a token straddles the line break keep its visible text in
            # the next context. Never append sampled instructions after it.
            if stop == "line":
                previous = self.codec({"ids": ids[:-1]}, until)
                require(line.startswith(previous), "invalid split inside an answer token")
                suffix = line[len(previous) :]
                pending = self.codec({"prompt": suffix}, until)[1:] if suffix else []
            responses[field] = answer(field, line)
            transcript.append(dict(field=field, tokens=ids, raw=utterance, stop=stop))
        if plan["task"] == "proposal":
            # Historical diagnosis has no successful parents to inherit.
            responses["parents"] = []
        return dict(
            text=canonical(responses),
            input_tokens=inputs,
            output_tokens=generated,
            prefill_s=prefill,
            routed_bytes=traffic,
            prefill_bytes=prefill_bytes,
            hot_slots=self.hot_slots,
            decode_bytes=traffic - prefill_bytes,
            decode_steps=generated - 1,
            protocol="archival interview",
            transcript=transcript,
        )
