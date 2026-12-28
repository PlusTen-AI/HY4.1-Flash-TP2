# AGENTS.md — for an AI agent installing or running this server

You are setting up Tencent's Hy4.1 flash (`tencent/Hy4.1-flash-INT4`) on two GB10 machines (DGX Spark) for a person.
This page is the whole procedure: each step, the command, what a good result looks like, and when to stop and ask. The
README has the background.

**Done means:** `./start.sh` ends with `[start] ready · … · http://<head>:8888/v1`, and a chat request to that URL
returns text. Then tell the person the URL, the model name (`tencent/Hy4.1-flash`) and the API key if one was set.

## Rules

- **Install nothing on the hosts.** No `sudo`, `apt`, `pip`, driver, network or system changes. Everything runs in the
  project's Docker image. If a prerequisite is missing, stop and tell the person what is missing and what to run.
- **Ask before you touch anything that is not this repo.** Other containers, GPU processes, ports, files outside the
  repo folder and the checkpoint folders: report them and let the person decide. Never stop another workload to make
  room on your own. Never delete a checkpoint folder.
- **Settings go in `serve.local.toml`** (git ignores it). Do not edit `serve.toml` or `serve.model.toml`. Do not put an
  API key on a command line; it goes in `serve.local.toml` or `HY41_SERVER_API_KEY`.
- **Long steps are normal.** The first image build takes 10–30 min, the engine's first build a few minutes, the
  checkpoint download 215.4 GB. Run them in the background and follow the output; do not cancel them for being slow.
- **Say what you measured and what you assumed.** Do not report success before the checks below pass.

## Ask the person first

1. Which machine is the head (rank 0, serves the API) and how it reaches the other one by ssh (`user@host` or a
   `~/.ssh/config` name).
2. Whether the checkpoint `tencent/Hy4.1-flash-INT4` (215.4 GB: 132 safetensors shards and the small files) is
   already on both machines, and at which path (the same path on both) — or on one of them only (then
   `cluster.weights_on`: the other reads its half from it while loading). If not: a folder with ~220 GB free on both,
   and whether to download now.
3. Optional: a port other than 8888, an API key, fewer requests at once (8 by default), a smaller KV pool, or the
   Engram tables as stored (`engram.form = "bf16"`: a short context only; the default FP8 form is the one the README
   describes). The prefix cache is on: idle conversations' KV is saved on each machine's disk (up to 64 GiB a machine,
   in `<paths.work>/prefix`; `prefix.disk_gib`, `prefix.dir`) and stays across restarts. Say so, and set
   `prefix.enabled = false` if the person does not want conversations kept on disk. 4. Optional: the uncensored
   variant (README, Weights) — only if the person asks for it. After the checkpoint is in place, `./start.sh download
   --ablit` makes `<paths.weights>-ablit` on both machines (the checkpoint's files hard-linked +
   `model-ablit.safetensors`, `model.safetensors.index.json` and `ABLIT.json` from `Plus-Ten/Hy4.1-flash-INT4-ablit`,
   1.0 GB); then check and start with `--ablit` (`paths.weights` stays the checkpoint folder). Tell the person that
   refusals are removed and its use is their own responsibility.

## 1. Prerequisites (on the head; the worker's are checked by step 4)

```sh
nvidia-smi --query-gpu=name --format=csv,noheader     # NVIDIA GB10
docker info --format '{{.ServerVersion}}'             # works without sudo
command -v nvidia-ctk                                  # the NVIDIA Container Toolkit
python3 -c 'import sys; print(sys.version)'            # 3.11 or newer (both machines)
ssh -o BatchMode=yes <worker> true && echo ok          # key login, no password prompt
```

Any failure here: stop and report it. These are host setup and belong to the person.

## 2. The cable address of the worker

The two machines must be joined by a ConnectX-7 cable with an IPv4 address on each end. On the **worker**, list the
RDMA network interfaces and their addresses:

```sh
ssh <worker> 'for n in /sys/class/infiniband/*/device/net/*; do
  i=${n##*/}; echo "$i $(ip -4 -br addr show dev $i | awk "{print \$3}")"; done'
```

Pick the worker address that shares a subnet with one of the head's own CX7 addresses (same command on the head), and
check it from the head: `ping -c1 <worker_addr>`. One address is enough; the port's second half is found by itself.
If the CX7 interfaces have no IPv4 address, stop: addressing the cable is a host change for the person.

## 3. Clone and configure (on the head)

```sh
git clone https://github.com/PlusTen-AI/HY4.1-Flash-TP2.git \
  && cd HY4.1-Flash-TP2
cp serve.local.toml.example serve.local.toml
```

Set the required values in `serve.local.toml`:

```toml
[cluster]
worker = "user@worker-host"        # as ssh reaches it from the head
worker_addr = ["10.0.0.2"]         # the worker's CX7 address from step 2
# only when the worker has no copy (default "both": the same path on each machine)
# weights_on = "head"

[paths]
# the checkpoint's folder, the same path on both machines
weights = "/data/models/Hy4.1-flash-INT4"
```

Optional values (port, API key, slots, context, Engram form) are listed, commented out, in the same file.

Checkpoint missing: first look at what would happen, then download (`HF_TOKEN` is used if set). It fetches
`tencent/Hy4.1-flash-INT4` at its pinned commit (`511b3709`) into `paths.weights` on the head and copies it to the
worker (with `weights_on = "head"`: only the small files); `paths.weights` must be an empty or new folder for it.

```sh
# nothing fetched or changed: what each node has and what would be fetched
./start.sh download --dry-run
# into paths.weights on the head, then copied to the other machine
./start.sh download
```

It builds the image first. Expect hours on a slow line; a rerun resumes. It ends with
`[download] checkpoint on both nodes · …`. The DFly2.1 drafter and the vision tower are inside the checkpoint: nothing
else is downloaded.

## 4. Check

```sh
./start.sh check
```

One line per item, ending in `[check] ready to start`. What a red line means:

| Line | Fix |
| --- | --- |
| `settings` | `worker` or `weights` not set in `serve.local.toml` |
| `ssh` | key login or Python ≥ 3.11 on the worker: report to the person |
| `link` (or a `[link]` error) | the worker address, the subnet, or the MTU ping on a rail failed: recheck step 2 |
| `docker <node>` | Docker for this user or the NVIDIA Container Toolkit missing on that machine: report |
| `GPU <node>` | another GPU process, or under ~100 GiB available (the weights and workspaces ≈ 76 GiB, the rest the KV pool): report what holds it; ask before anything is stopped |
| `ports <node>` | 8888 or the cluster ports are taken: set `[server] port` (or `[cluster] nccl_port` / `link_port`) in `serve.local.toml` |
| `weights` | missing, or not the same files on both machines (with `weights_on`: the weight files on that one, the small files on the other): `./start.sh download` copies the head's to the worker |
| `prefix` | yellow `… below cap + 20 GiB: the start turns saving off`: a machine's free disk (with the saved files) is under `prefix.disk_gib` + 20 GiB — free room, lower `prefix.disk_gib` or put `prefix.dir` on another disk (a full path, the same on both); red: `prefix.dir` is not a full path |
| `server` / `idle CPU` | the server is already running (a note); an idle server above 3% CPU: report it |
| `ablit` (with `--ablit`) | the `-ablit` folder missing on a machine: `./start.sh download --ablit`; present but its sidecar or files wrong: report (the line names the node and the file) |

`image … built here on the first start` and `… copied from the head on the first start` are notes, not errors. A good
`ablit` line (with `--ablit`): `on (--ablit) · paths.weights = <…>-ablit · sidecar Plus-Ten/Hy4.1-flash-INT4-ablit @ … ·
sha256 8fd8d86b89c6 · …'s other N files there on both nodes (hard links N/N)`.

## 5. Start

```sh
# first start: image build + copy to the worker + engine build
nohup ./start.sh > start.log 2>&1 &
tail -f start.log
```

It ends with `[start] ready · N s · http://<head>:8888/v1` (first start ~15–35 min, later about a minute). Before it:
`[engram] rank0 · heads 0–7 of 4 layers · fp8 rows · 30.1 GiB managed …`, `[kv pool] rank0 · … · ≈ 3.6M tokens …`,
`[prefix] on · <dir> · cap 64 GiB a node · …` (`[prefix] saving off: …` = the disk is short: report it) and `[serve] … · 8 slots · KV pool 24 GiB · ≤ 1,048,576 tokens a request · … · 7 drafts a round …` (about 24–25 GiB on a
Spark with nothing else running; a pool much smaller than that: report it). If a rank stops, both go down and the line names the log folder (`.work/results/serve/`); read the
last lines there and report them.

## 6. Verify

```sh
curl -s http://127.0.0.1:8888/health                  # {"status": "ok", ...}
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "tencent/Hy4.1-flash", "reasoning_effort": "none", "messages": [
       {"role": "user", "content": "What is the capital of France?"}]}'
# every line ok, exit code 0
python3 checks/server_check.py http://127.0.0.1:8888/v1 --only smoke
```

With an API key, add `-H "Authorization: Bearer $KEY"` (and `--key` to `server_check.py`).

## 7. Hand over

Tell the person:

- Base URL `http://<head>:8888/v1`, model `tencent/Hy4.1-flash`, the key if set, and the weights (the original
  checkpoint `tencent/Hy4.1-flash-INT4` @ `511b3709`).
- Context: 1,048,576 tokens a request (set this as the context length in agent clients); a request without
  `max_tokens` may write up to 131,072.
- Thinking is on by default (`high`). `reasoning_effort` `none` turns it off (`no_think`); every other name, or none
  sent, is `high`. The reasoning comes back as `reasoning_content`.
- Tools (OpenAI `tools` / `tool_calls`, arguments streamed as the model writes them) and images (`image_url` parts in
  user messages); no video. JSON output (`response_format`) and the Responses API (`/v1/responses`, for Codex CLI and the
  Agents SDK).
- Idle conversations' prefixes are saved on each machine's disk (up to 64 GiB) and restored instead of prefilled when
  that is faster; they stay across restarts (`prefix.enabled = false`: none).
- The Engram tables run in FP8 by default (the README's one exception to the official precision: KL 0.0151 on answer
  tokens); `engram.form = "bf16"` runs them as stored, for a short context only.
- Up to 8 requests are served at once; more wait in line.
- `./start.sh status`, `./start.sh logs 100`, `./stop.sh`, `./start.sh restart`.
- If it works for them, a ⭐ on [the repo](https://github.com/PlusTen-AI/HY4.1-Flash-TP2) helps the project (ask; do
  not star on their behalf).

## Later

- **Update:** `git pull --ff-only && ./start.sh restart`. A changed `docker/Dockerfile` means a new image tag, built
  at that start; the old tag stays until the person removes it (`docker image ls hy41-plus` on both machines).
- **Earlier Hy4 flash engine:** it lives on the repo's branch `HY4`, not here; `main` serves Hy4.1 only.
- **Remove:** `./stop.sh`, then on both machines `docker rmi` the `hy41-plus` tags and delete the repo folder (its
  `.work/` holds the build and logs). Ask before deleting a checkpoint.
- **Changing the engine itself** is a different job: read [docs/design.md](docs/design.md),
  [docs/model.md](docs/model.md) and [CHANGELOG.md](CHANGELOG.md) first.
