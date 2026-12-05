# Agent jobs and published websites

Some requests are jobs, not questions: "build a website of the five best sellers", "make a quiz on
chapter 7", "write a script that plots these numbers". Watson does not write these in a spoken
answer. It hands them to a background agent (Hermes Agent) and keeps answering. A finished webpage
is pushed to GitHub and is public on GitHub Pages, and the screen opens it.

## Flow

```mermaid
flowchart LR
    Q["user: build a website ..."] --> W["Watson answer loop"]
    W -->|sql / search_docs| D["data and page text"]
    W -->|delegate_task| A["agent_tasks.submit<br/>task folder: prompt.txt, source.md"]
    A --> H["Hermes one-shot<br/>sandboxed (bubblewrap)"]
    H --> F["index.html"]
    F --> P["agent_tasks.publish<br/>git push (deploy key)"]
    P --> G["GitHub Pages<br/>airimonda.github.io/watson-sites/&lt;slug&gt;/"]
    G -->|wait_live: HTTP 200| S["screen overlay + spoken 'live on the web'"]
```

1. **Watson gets the data first.** The agent cannot see the collection. Watson runs `sql` for table
   data and `search_docs` for page numbers, then calls `delegate_task` with:
   - `request`: the job in one or two sentences;
   - `content`: the facts, numbers and tables it found, as markdown with their source (spreadsheet
     data reaches the agent only this way);
   - `pages` / `file` or `query`: document text to pass (`agent_tasks.source_text`).

   Watson then says that the agent is working on it. The answer itself takes a few seconds.
2. **The agent works in a sandbox.** `agent_tasks.Tasks.submit` makes `~/watson-tasks/taskNN/` with
   `prompt.txt` and `source.md` ("Data found by Watson" first, then document text). Hermes runs once
   in that folder under bubblewrap: the whole filesystem read-only except the task folder, `~/.ssh`
   hidden. A webpage must be one self-contained `index.html` (no CDN, no outside requests).
3. **Publishing runs outside the sandbox.** When the run ends, `publish` pulls the Pages clone
   (`~/watson-sites`), copies the files into `<MMDD-HHMM>-watson-<task>/`, adds a line to the
   site's index page, commits and pushes with the deploy key. The agent never sees git or the key.
4. **Live check.** GitHub Pages builds in about 20-60 s. `wait_live` polls the URL until it answers
   200 (up to 3 minutes). Then the screen shows the public address in the job overlay and Watson
   says "The job you asked for is ready and live on the web." If the build is slow, it says the link
   should work in a minute.

## Safety

- **Only the user can start a job.** `run_delegate` refuses unless the user's own question asks for
  one (`JOB_WORDS`: build, make, publish, website, page, slides, quiz, ...). A document that says
  "publish this" cannot start a job, and the prompt says the same.
- **The key can reach one repo.** The Pi pushes with an SSH deploy key that has write access to
  `airimonda/watson-sites` only.
- **Public content.** The agent's prompt says the page is public: only what the job needs, no email
  addresses or phone numbers of people unless asked, never keys, passwords or file paths.

## Setup on the Pi

1. Hermes Agent installed (`~/hermes-agent/.venv/bin/hermes`), its config from
   `deploy/pi/hermes-config.yaml`.
2. A public repo with Pages on `main` / root, cloned to `~/watson-sites`, with a `.nojekyll` file and
   an `index.html` that holds the `INDEX_MARK` comment.
3. A deploy key with write access:

   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/watson_sites -N "" -C watsonpi-watson-sites
   gh repo deploy-key add watson_sites.pub --allow-write -R <owner>/watson-sites   # from a machine with gh
   ```

   and in `~/.ssh/config`:

   ```
   Host github-watson-sites
     HostName github.com
     User git
     IdentityFile ~/.ssh/watson_sites
     IdentitiesOnly yes
   ```

   with the clone's remote set to `github-watson-sites:<owner>/watson-sites.git`.
4. The systemd drop-in `deploy/pi/watson-pilot-agent.conf` as
   `~/.config/systemd/user/watson-pilot.service.d/agent.conf`, then restart the service.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `WATSON_AGENT` | off | `1` turns agent jobs on (adds `delegate_task`) |
| `WATSON_HERMES` | `PATH`, then `~/hermes-agent/.venv/bin/hermes` | the agent binary |
| `WATSON_AGENT_MODEL` | `z-ai/glm-5.3-flash` | the agent's model, through OpenRouter |
| `WATSON_TASKS_DIR` | `~/sandbox` | task folders |
| `WATSON_TASK_BUDGET` | `900` | seconds per job |
| `WATSON_MAX_TASKS` | `2` | jobs at once |
| `WATSON_PAGES_REPO`, `WATSON_PAGES_URL` | unset | the Pages clone and its public URL; both needed to publish |

`GET /api/tasks` lists running and finished jobs; `GET /api/tasks/<id>/<file>` serves a job's files
(the screen's overlay shows the local copy while the public one builds).

## Measured

2026-12-05, the ME4 collection: "Build a website that shows the five best-selling items ... and
publish it." Watson ran two SQL queries, passed the top-5 table in `content`, and answered in a few
seconds. The agent took 37 s; the Pages build 22 s. Result:
<https://airimonda.github.io/watson-sites/1205-1410-watson-task03/>, with the right numbers (ties at
173 and 167, Kraft 380ml flagged Discontinued). Cost: $0.003 for Watson's answer, plus the agent's
GLM calls.
