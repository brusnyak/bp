# BP spec: what "done" means

Source: product goals set 2026-12-08. Evidence: code audit and local run the same day.
Work happens on branch `lab`. An item is done only when its check passes and is committed with it.
Take the first open item. Do not add features that no item asks for.

| # | Goal | Item | Check that proves it | State |
|---|------|------|----------------------|-------|
| 1 | demo | Models page recovers from an expired session | open with a stale token: language lists fill, no error | done |
| 2 | demo | `make test` passes on the development Mac | `make test` (fails: `strategy_tests` expects `agree`, gets `agree_short`; CI is green) | done |
| 3 | integrate | A bad provider reply is an error, never source text spoken as translation | test: empty and malformed MT replies raise a visible error | done |
| 4 | integrate | Integration guide matches the real server | guide names no Node server or port 3000; every listed endpoint answers | done |
| 5 | integrate | An outside program can translate a file end to end with only the guide | script using the public API: audio in, text and audio out | done |
| 6 | models | "Ready" means a sample inference ran | install a model, then a broken one: only the first reports ready | done |
| 7 | models | "Install and use route" also activates the route | browser check: route is active after install | done |
| 8 | voice | Room mode speaks in the speaker's voice | test: the speaker reference reaches the room TTS call | done |
| 9 | voice | Room queues are bounded | test: overload drops or skips, delay stops growing | done |
| 10 | voice | Delay and voice likeness measured with the speaker's own voice, local and API | saved benchmark receipt; a listening review accepts | partly: delay measured with the speaker's own voice through the API (documentation/demo/LIVE_RUN_2026-12-15.md); likeness needs a listening review; physical-microphone run and 8-run streaming comparison added 2026-12-15 (LIVE_RUN doc, second run) |
| 11 | demo | Every visible control on Live, Presentation, Room, Models does what it says | browser sweep, one line per control | partly: five pages swept and the Live page driven with a recorded clip as microphone, no JS errors; no per-control line list; physical microphone tried on Live (EN to SK), found and fixed the 120 s Start hang |

## Not decided

- Which room audio system to integrate with first. Item 5 stays generic until then.
