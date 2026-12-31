# JEPA exploration on the MacBook, started 2026-12-27

## Owner's prompts, verbatim

1. "plan a proper JEPA test with a trained model, and also throw the old stuff on git main , and push so that the gpu machines can commence, i wanna investigate a jepa concept properly"

2. "also clean the trash in the repo,"

3. "1. clean the scratch folder, most of it should be junk
2. i dont have a jepa concept idea, you may draft various ideas, and then run and test them via training, and see how they compare, lets play around, you may delegate agents to make and test new ideas, but in parallel testing is probably best,
3. I know we are limited on how much data we can have here, so what if to get an euqal baseline you just copy the structures of the big boys and train them on the same data of our experimental models. you may use as much of my mac's processing time as you want,


Side notes:

4. the opencode app is installed, if possible you may use that app, or gimme a prompt to let the modles work on something else. I have loads of api to spend, and i NEED something to work here
5. lets get rid of old weights from the last batch and stuff, i want to reduce the repo size cuz too mcuh of my disk is being taken from this"

## What this authorizes
Local training on this Mac (no time cap), public data and weight downloads, subagents, OpenCode with OpenAI models (paid API).
Not authorized: remote or paid compute, rewriting git history.

## Limits kept
- AGENTS.md storage and download caps. This campaign: at most 8 GB of new downloads (the owner wants a small repo). Everything under
  `DepthModelMax_Research/.scratch/jepa_mac_20261227/`, listed in its `downloads.jsonl`.
- ARKitScenes licence: accepted by the owner 2026-12-20 (personal non-commercial research).
- Never fetch V6-locked groups. Never use the VOD-E038 holdout or dev-estimate buckets.
- Arms are ranked on the dev split only. The test split is read once, for finalists.
- State the protocol (U: no camera given; K: camera given; raw or oracle-scale) next to every number.

## Question
Which model structure and which JEPA-style training signal gives the best single-photo metric depth, when every arm has the same
encoder, the same labelled photos, the same steps and the same score? Plan it starts from: REASONED_IDEAS.md, Round 22.
