"""Emit the study requests without exposing tests or solutions to the model."""
import argparse
import json
from pathlib import Path

cli = argparse.ArgumentParser()
cli.add_argument("suite", choices=["heldout", "confirm", "original", "development"])
args = cli.parse_args()
cases = Path(__file__).with_name("study") / (args.suite + "-tasks.json")
prefix = ("Implement this Python 3.13 function. Return only valid Python source with the given signature. "
          "Use the standard library only. No examples, explanations or test code.")
for row in json.loads(cases.read_text()):
    prompt = "\n".join([prefix, row["signature"], row["prompt"]])
    print(json.dumps({"model":"glimmer", "messages": [{"role":"user", "content":prompt}], "temperature":0,
                      "reasoning_effort":"low", "max_tokens":768, "stream":False}))
