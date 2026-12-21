"""Use a preinstalled tokenizer, with no Hugging Face code or network loads."""

import json
import sys

from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(sys.argv[1])
for line in sys.stdin:
    request = json.loads(line)
    if "prompt" in request:
        ids = tokenizer.encode(request["prompt"], add_special_tokens=False).ids
        out = [100000] + ids
    else:
        out = tokenizer.decode(request["ids"], skip_special_tokens=True)
    print(json.dumps(out), flush=True)
