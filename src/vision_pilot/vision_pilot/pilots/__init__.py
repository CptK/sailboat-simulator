"""Pilots: anything with decide(Observation) -> Decision and settings() -> dict.

- `decide` gets everything the pilot may know and returns its answer. It must not raise: a
  failure goes into Decision.error, and the boat keeps its course. In realtime mode it runs on a
  worker thread.
- `settings` returns what identifies the pilot in run.json (its name, model, options).

ClaudePilot asks a Claude model; ScriptedPilot cheats with the target's position and is the
baseline that needs no API.
"""
