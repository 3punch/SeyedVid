# SeyedVid

24/7 CPU video worker on GitHub Actions.

- Prompt queue: GitHub Issues (label `video`), or a Telegram bot (optional).
- Model: **Wan 2.1 T2V 1.3B**, 4-step distilled GGUF (`lightx2v/Wan2.1-T2V-1.3B-Distill-Models`
  conversion), run with [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) on CPU.
- Output: MP4 (H.264). Default 832×480, 49 frames, 16 fps (about 3 seconds).
- Loop: every 6-hour job queues the next one with `workflow_dispatch` (no PAT needed), and a
  6-hour `schedule` is the backup trigger. A `concurrency` group keeps exactly one worker running.

## Why not the CausVid LoRA?

stable-diffusion.cpp does not support CausVid LoRA for Wan 2.1 1.3B. CausVid is causal
(frame-by-frame), so it needs a new sampling mode that sd.cpp does not implement
([issue #973](https://github.com/leejet/stable-diffusion.cpp/issues/973)).

Instead we use lightx2v's **4-step distilled full model** for Wan 2.1 T2V 1.3B. It is
non-causal and samples like a normal Wan model (4 steps, cfg 1, euler, simple, flow-shift 7).
The GGUF file has exactly the same 825 tensor names as the `calcuis/wan-1.3b-gguf` file that
sd.cpp documents for Wan 2.1 T2V 1.3B, so sd.cpp's normal Wan loader accepts it.

## Before your first run

Merge these files into the **default branch**. `workflow_dispatch` only runs a workflow file
that exists on the default branch, and the chain always dispatches the default branch.
The repository must be **public** (free standard runners, 4 vCPU / 16 GB RAM) for a 24/7 loop.

## Step 1: measure the real runner time (bench)

Run **Actions → Video bench (Wan 2.1 1.3B, CPU) → Run workflow**. It also runs automatically
when `.github/workflows/video-bench.yml` changes on `main`.

The job downloads sd.cpp plus models, generates one clip, and writes a table to the job
summary: CPU/RAM/disk, model prep time, sampling time, decode time, total wall time, and the
MP4 (also uploaded as the `video-bench` artifact).

Use bench to:

1. Confirm the model loads and the clip looks right.
2. Set `SEYED_ESTIMATED_CLIP_MINUTES` in `.github/workflows/video-worker.yml` to roughly
   2× the measured sampling time.
3. Pick the default `frames`/`decoder` for the worker:
   - frames: `33` (2 s), `49` (3 s), `65` (4 s), `81` (5 s). Must be `4n+1`.
   - decoder: `tae` (tiny decoder, low RAM, fast, slightly softer) or `vae`
     (full Wan VAE, heavier RAM/time; uses `--vae-tiling`).

## Step 2: start the 24/7 loop

Run **Actions → Video worker (24/7 loop) → Run workflow** once, wait for the `schedule`,
or push a change to `.github/workflows/video-worker.yml` or `scripts/seyedvid.py` on `main`
(that pushes trigger the worker automatically).
Each worker job:

1. Queues the next worker run (`workflow_dispatch`) and then processes the queue.
2. Takes the oldest open issue that has the `video` label (or a title starting with `[video]`).
3. Generates the clip, uploads it as an asset of the `videos` release, posts the link in the
   issue, adds `done`, and closes the issue.
4. Stops taking new prompts when less than `SEYED_ESTIMATED_CLIP_MINUTES + 3` minutes remain
   in the 330-minute budget, exits, and the queued run starts immediately.
5. If a clip is still running when the budget ends, the process is stopped, the issue stays
   open, and the next run retries it.

To stop the loop: cancel the queued worker run and disable the workflow
(**Actions → Video worker → ⋯ → Disable workflow**).

### Failure backoff

If a worker job fails (for example a broken download before the worker starts), the queued
next run would start right away and fail again. The last step of the job runs only on
failure and sleeps first:

- It counts consecutive failed `video-worker.yml` runs before this one and sleeps
  `600 s × 2^count`, capped at `7200 s` (10 min, 20, 40, ... up to 2 h).
- A successful run resets the delay to 10 min.
- If the script itself is unavailable (for example checkout failed), it falls back to
  `sleep 900`.
- Tune it with `SEYED_BACKOFF_BASE_SECONDS` and `SEYED_BACKOFF_MAX_SECONDS` in the worker
  workflow. Test the delay with `python3 scripts/seyedvid.py backoff --dry-run`.

## Queue a prompt

**Issues → New issue → Video request.** Write the prompt in English (best results for Wan),
optionally set a seed (default is the issue number). You can also open an issue titled
`[video] <prompt>`.

## Telegram bot (optional)

Send a prompt to a Telegram bot, get the video back in the same chat.

Setup:

1. In Telegram, open [@BotFather](https://t.me/BotFather), send `/newbot`, and copy the token.
2. In the GitHub repository: **Settings → Secrets and variables → Actions → New repository
   secret**. Name: `TELEGRAM_BOT_TOKEN`. Value: the token from BotFather. Do not commit the
   token to the repository and do not paste it in an issue.
3. Optional: create a repository **variable** `TELEGRAM_ALLOWED_CHAT_IDS` with your numeric
   chat id (comma-separated for more people). If it is empty, any chat that finds the bot can
   queue videos. Send `/id` to the bot to see the chat id.
4. Start the worker (**Actions → Video worker → Run workflow**) if it is not running yet.
   A worker that is already running keeps the old environment until its next chained run, so
   re-run (or cancel and run) the workflow once after adding the secret.

How it works:

1. A background poller in the worker long-polls Telegram `getUpdates` (25 s wait) for the
   whole job, so it keeps working while a clip renders.
2. Each text message becomes an issue with labels `video` and `telegram` within seconds, and
   the bot replies `✅ پرامپت ثبت شد (#N)`. The main loop wakes at once when a new issue
   appears.
3. When the clip is ready, the bot sends the video in reply to that message, with the prompt,
   seed, and release link. On failure it sends a short error message with the issue link.
4. Commands: `/start` or `/help` shows usage, `/id` shows the chat id. Other `/...` messages
   are ignored.

Notes:

- Prompts sent during a clip are registered and confirmed immediately, and render later.
  Clips are still rendered one at a time, oldest issue first, so videos come out in the order
  the prompts arrived.
- If no worker job is running (between jobs, or after a stop), Telegram keeps the messages for
  up to 24 hours and the bot handles them when the worker is back.
- No extra state is stored: duplicates are detected from the hidden marker in each issue body
  (`<!-- tg:chat_id:message_id -->`), and processed updates are confirmed on Telegram.
- Delivery: video by release URL when the file is ≤ 20 MB, multipart upload when ≤ 50 MB,
  otherwise a text message with the link.
- Without the `TELEGRAM_BOT_TOKEN` secret the bot is off and the worker only uses the issue
  queue.
- Test the token and pending messages once with `python3 scripts/seyedvid.py telegram` (needs
  `GITHUB_TOKEN`, `GITHUB_REPOSITORY`, `TELEGRAM_BOT_TOKEN`).

## Settings (`.github/workflows/video-worker.yml`)

| Variable | Default | Meaning |
|---|---|---|
| `SEYED_FRAMES` | `49` | Frames, `4n+1` |
| `SEYED_STEPS` | `4` | Steps (the 4-step distill model uses 4) |
| `SEYED_WIDTH` / `SEYED_HEIGHT` | `832` / `480` | Resolution |
| `SEYED_FPS` | `16` | Output fps |
| `SEYED_DECODER` | `tae` | `tae` or `vae` |
| `SEYED_WORK_BUDGET_MINUTES` | `330` | Work time before the worker exits (job limit is 355) |
| `SEYED_ESTIMATED_CLIP_MINUTES` | `90` | Update from bench |
| `SEYED_POLL_SECONDS` | `60` | Queue (and Telegram) poll interval when idle |
| `TELEGRAM_ALLOWED_CHAT_IDS` | empty | Optional repository variable; allowed chat ids |
| `SEYED_EXTRA_ARGS` | empty | Extra sd-cli flags (optional) |
| `SEYED_SDCPP_TAG` | empty | Pin a sd.cpp release tag (empty = latest) |

## Files

- `scripts/seyedvid.py` — download, generate, bench, worker, Telegram bot, chain dispatch (stdlib only).
- `.github/workflows/video-bench.yml` — manual timing test.
- `.github/workflows/video-worker.yml` — 24/7 chained worker.
- `.github/ISSUE_TEMPLATE/video.yml` — prompt form (adds label `video`).
- `.seyedvid/` — cached sd.cpp and models (gitignored, cached by Actions).
- `out/` — generated MP4/log (gitignored, uploaded as artifact in bench).

## Models and disk

| File | Size |
|---|---|
| `wan2.1-t2v-1.3b-4step-distill-Q8_0.gguf` | 1.54 GB |
| `umt5-xxl-encoder-Q5_K_M.gguf` | 4.15 GB |
| `wan_2.1_vae.safetensors` | 0.25 GB |
| `taew2_1.safetensors` | 0.02 GB |

About 6 GB total. No Python packages are installed (no torch, no pip cache). The Actions
cache limit is 10 GB. The standard `ubuntu-latest` runner has 4 vCPU / 16 GB RAM / 14 GB SSD
in a public repository (2 vCPU / 8 GB RAM in a private one), so keep the repository public.

## Notes

- **GitHub terms:** GitHub's Actions terms say free hosted runners are for producing, testing,
  deploying, or publishing the repository's own project, and not for unrelated continuous
  workloads. A 24/7 bot on a public repo can be limited by GitHub. If that becomes a problem,
  run the same worker on a self-hosted runner or a free GPU (for example Kaggle T4 x2).
- Timings on the runner are unknown until the bench runs; the first bench may take hours for a
  33-frame clip. Start with `frames=33` and `decoder=tae`.
- The `videos` release holds all output MP4s. Release assets are limited to 2 GB each.
- The 4-step GGUF is a community conversion (anonymous Hugging Face account) of
  `lightx2v/Wan2.1-T2V-1.3B-Distill-Models`. Swap the URL in `scripts/seyedvid.py` if you
  prefer another conversion.
