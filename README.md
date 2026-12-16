# BTD6 self-learning bot

A Python program that plays Bloons TD 6 by itself, overnight, and gets better from its own games.
It looks at the screen (screenshots + OCR), clicks/presses keys like a player, and learns with a
**masked Double-DQN with n-step returns** (pure NumPy - no PyTorch/CUDA, so your GPU stays free for the game).

## What it learns (and what it doesn't)

Every decision is one of ~33 actions: **start the round / buy tower type X / upgrade path P of tower type X**.
The network learns *strategy*: what to buy, when to save up for the expensive stuff, when to put money into
upgrades, when to just press play. Reward = rounds survived, minus lives leaked, big bonus for winning.

Hard-coded on purpose (so ~30-60 games a night is enough to learn something): *where* towers go (the spots
you record, best first), *which* tower gets the next upgrade (the most-upgraded one of that type), and the BTD6
upgrade rules. It also **figures out the game as it plays** and remembers it in `knowledge.json`:
real tower/upgrade prices (from the money drop), spots/hotkeys that don't work, XP-locked upgrades.

Limits: land towers only, no hero/abilities/targeting changes, one map + difficulty per brain.

**Be realistic:** a real game takes ~10-20 min, so a night is roughly 30-50 games - that's very little data for RL.
Expect it to quickly stop wasting money / failing placements, and slowly improve its builds over several nights
(everything is saved and resumes automatically). On the built-in simulator it climbs from ~22 to ~25 rounds in 250
games; the real game will be noisier. It will not beat the game on night one.

> **Not tested against the real game.** I built this without access to BTD6. Everything that doesn't need the game
> is tested (`selftest.py`: learning math, game rules, checkpoints, screen matching, OCR on synthetic HUD digits,
> and the click/wait/round logic against a fake game). The screen-reading side needs YOUR calibration - do the
> `diagnose.py` checks below before leaving it unattended.

## Setup (Windows, Python 3.10+)

```
pip install -r requirements.txt
python selftest.py                       # 10 checks, a few seconds
python train.py --sim --episodes 200     # watch it learn on the fake game (~1 min), then: python report.py
```

## Prepare BTD6

* Play on the **primary monitor**, fullscreen or borderless, same resolution every time.
* Pick one map + difficulty (suggested: Monkey Meadow, Easy, Standard) and don't change it. If you pick something
  else, edit `config.json` -> `game` (max_round / start_lives / cost_mult; Easy 40 rounds, 200 lives, x0.85).
* Settings: **Auto Start OFF**. Open Settings -> Hotkeys and check the tower hotkeys match `towers` in `config.json`
  (defaults: Q dart, W boomerang, E bomb, R tack, T ice, Z sniper, A wizard, H banana farm).
* Use a mode with no online scoring (plain Easy/Medium standard game). Don't point a bot at Races, Boss events,
  Contested Territory or co-op.

## Calibrate (~10 min, once per map/resolution)

```
python calibrate.py
```
It talks you through it: switch to BTD6, hover the thing, press **F8** (F9 = skip/finish). It records the money/lives/round
numbers, the Play button, the Defeat banner, your tower spots (best first, ~80 px apart, away from the shop panel), an
empty "safe click" spot, and the clicks that start a new game from the Defeat screen / pause menu.
Redo one part with `python calibrate.py --only slots` (also: hud, play, ff, defeat, victory, safe, reset_defeat,
reset_victory, reset_restart, recover). Tip: the fast-forward icon (`ff`) makes rounds ~3x faster - worth recording.

## Verify (don't skip!)

```
python diagnose.py              # live readout: money/lives/round + what screen it thinks it sees
python diagnose.py --slots      # mouse tours your tower spots
python diagnose.py --hotkeys    # presses each tower hotkey; a ghost tower should follow the cursor
python diagnose.py --buy        # buys one tower, checks the money drop = full end-to-end test
```
If numbers are wrong, look at the crops in `debug/` and adjust `ocr.threshold` in `config.json` (default 190 = "bright text").

## Run overnight

Start a fresh game (round 1, Play button visible) - or sit on the Defeat screen - then:
```
python train.py --hours 9
```
Stop any time: **F10**, fling the mouse to the **top-left corner**, or Ctrl+C. It keeps the PC awake, saves after every
game, and gives up cleanly (instead of clicking blindly) if it loses track of the game 3 times in a row.

Morning: `python report.py` (progress per 10 games, last builds, learned prices, disabled towers).
Everything lives in `runs/<run_name>/` - that folder is the bot's brain (`model.npz`, `replay.npz`, `knowledge.json`,
`episodes.csv`, `train.log`). New map? change `run_name` in `config.json` and recalibrate the slots.

## If something's off

| Symptom | Fix |
|---|---|
| "could not read the money counter" | `diagnose.py`, check `debug/money_*.png`; tighten the box (digits only) or change `ocr.threshold` |
| "the round never started" | game not focused / start key rebound / Play-button anchor wrong - rerun `--only play` |
| Tower type shows under "Disabled" | its hotkey is wrong or it's locked; fix `config.json`, delete that entry in `knowledge.json` |
| Stuck on a popup after a game | `calibrate.py --only recover` and record the OK/Continue buttons |
| Slots clicking the wrong places | resolution changed - rerun `calibrate.py` |

## Files

`train.py` main loop | `calibrate.py` / `diagnose.py` setup tools | `report.py` summary | `selftest.py` tests |
`btd6ai/dqn.py` learner | `buildmodel.py` action space + rules | `envbase.py` rewards/bookkeeping |
`game_io.py` screen/OCR/input | `real_env.py` live game | `sim_env.py` fake game | `config.py` defaults (all tunables)

## Notes from the live calibration (Windows, BTD6 on Steam)
- **Turn Auto Start OFF** (pause menu -> Auto Start). The bot buys between rounds and relies on the idle Play button.
- Run BTD6 on the **primary monitor** and keep other windows (Explorer, consoles, Discord popups) off it. The bot clicks fixed pixel spots.
- Calibrated so far: HUD digits, Play/FF/Defeat anchors, the red cancel-X "placing" anchor (needed because the first Dart Monkey is *free* at the start of a game), tower slots, safe click, mid-game restart and defeat -> new game. Victory and popup dismissers are optional (`calibrate.py --only victory`, `--only recover`).
- The money region is the digits only (no `$`); the bot widens it to the right and trims to the glyphs, so `$1,365` and `$12,345` read fine.
- `00_btd6_train_test.bat` = one real episode; `00_btd6_train_overnight.bat` = `train.py --hours 9` (starts minimized; F10 stops, or fling the mouse to the top-left corner); `00_btd6_report.bat` = morning summary.
