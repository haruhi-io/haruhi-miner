# Haruhi miner

Mine [Haruhi](https://haruhi.io) by answering AI requests with your computer's CPU and RAM. Each block's work is real inference. You don't need a graphics card, and you don't need to open any ports on your router.

**Testnet only for now. Testnet coins are worthless,** and the network may be reset.

**Experimental software, provided as-is.** The testnet and the software come with no warranty of any kind. The network may break, stop, change or be reset at any time. Taking part earns nothing on mainnet: no testnet balance or activity carries over, and there are no airdrops or retroactive rewards.

## What you need

- A 64-bit CPU from roughly 2013 or later (Intel Haswell or newer, any AMD Ryzen).
- 4 GB of free RAM for the default model (TinyLlama 1.1B), and about 1 GB of disk.
- Docker: [Docker Desktop](https://www.docker.com/products/docker-desktop/) on Windows or macOS, or Docker Engine on Linux.

## Start mining

```sh
docker run -d --name haruhi-miner --restart unless-stopped \
  -p 127.0.0.1:8765:8765 \
  -v haruhi-miner:/data \
  ghcr.io/haruhi-io/haruhi-miner:testnet
```

Then watch it start:

```sh
docker logs -f haruhi-miner
```

On the first start, the miner:

1. **Downloads the model** (about 670 MB) from Hugging Face and checks it against the network's pinned hash. If the file doesn't match, it's deleted and the miner stops.
2. **Creates your miner key** (`/data/node.json`). The network names you after this key (`m-…`), so nobody else can pose as your miner.
3. **Creates your payout wallet** (`/data/wallet.json`) and prints its address. Rewards for your work go there.

When you see `connected to https://gateway.haruhi.io as m-…`, you're mining.

Prefer Compose? `docker compose up -d` in this folder does the same.

Then open **http://127.0.0.1:8765/** in a browser on the same computer to see your dashboard. Docker and Compose both publish it to this computer only. More in [Your dashboard](#your-dashboard).

## More than one gateway

A gateway hands out jobs and passes your answers on. Your miner can serve
several at once: give `GATEWAY_URL` every gateway, comma-separated, and it
pulls from all of them. If one goes down, the others keep it earning,
and the dashboard switches to one that answers.

```sh
-e GATEWAY_URL=https://gateway.haruhi.io,https://gateway2.haruhi.io,https://gateway.example.org
```

Public gateways today:

| Gateway | Run by |
|---|---|
| `https://gateway.haruhi.io` | the Haruhi project |
| `https://gateway2.haruhi.io` | the Haruhi project, on a second machine with its own chain node |

Run a gateway others can use? Ask in the Discord to be listed here. Every
gateway sees the prompts of the jobs it hands out, and each sets its own rules,
so add only ones you trust.

## On Windows

The miner runs in Docker Desktop on 64-bit Intel or AMD Windows PCs (the image is x64 only, so Arm-based Windows PCs aren't supported).

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) with its default WSL 2 backend, start it, and wait until it says the engine is running. In its settings, turn on **Start Docker Desktop when you sign in**: the miner only runs while Docker Desktop does.
2. Open PowerShell and run the start command on one line. PowerShell doesn't understand the `\` line breaks above:

   ```powershell
   docker run -d --name haruhi-miner --restart unless-stopped -p 127.0.0.1:8765:8765 -v haruhi-miner:/data ghcr.io/haruhi-io/haruhi-miner:testnet
   ```

3. `docker logs -f haruhi-miner` and the dashboard work the same as on other systems.
4. For the balance check below, type `curl.exe`, not `curl`. In Windows PowerShell, `curl` is another command.
5. To stop or update, run the commands below one at a time. Windows PowerShell doesn't accept `&&`.

**RAM.** Docker Desktop runs containers inside WSL 2, which gets only part of your RAM (by default half of it), and the miner sees only that part. That's enough for the default model. For the 8B or 120B model, give WSL more: create a file named `.wslconfig` in your user folder (`C:\Users\<you>`) containing

```ini
[wsl2]
memory=24GB
```

with the amount you want to offer, run `wsl --shutdown` in PowerShell, then start Docker Desktop again.

## Your dashboard

Open **http://127.0.0.1:8765/** in a browser on the same computer. It shows whether you're connected, your model, jobs done, coins earned and your payout address. It can show your wallet's seed phrase for backup. You can also pick the model and set CPU threads, batch slots and the RAM you offer.

The model list has every model the network pins a download for. A model that needs more RAM than you offer is greyed out: raise the RAM first. Settings are saved in the volume and apply when you press **Restart miner**. A new model is downloaded and checked before it runs. If that fails, the miner goes back to `MODEL_ID`. If you set `MODEL_PATH` to your own model file, the model list is off.

**Stop mining** finishes the jobs in hand, then unloads the model and takes no more jobs. The dashboard stays open, with a **Start mining** button to start again. The stop holds through a container restart or a reboot. Starting the miner yourself from a terminal also starts mining again. While stopped, the miner still answers spot checks on jobs it already did, because a missed check costs that job's pay. The dashboard shows how many jobs can still be checked. Wait until that reaches 0 before you shut the computer down or remove the container. That takes at least half an hour after the last job.

The `-p 127.0.0.1:…` part keeps the dashboard private to your computer. Don't change it to `-p 8765:8765`: that would let other machines on your network open it, and the page can show your seed phrase.

## Spend your coins: the Ask page

The top of the dashboard is an **Ask** box. It pays for a question from your payout wallet, so the coins your computer earned buy answers from any model on the network, including ones too big for your machine.

1. Type a question, or paste text to summarize, translate or explain. Pick a model and an answer length. The page shows an estimated price.
2. Press **Get price**. The gateway picks a miner and quotes the exact price; nothing is signed yet. The quote is held for about 100 seconds.
3. Press **Pay & ask**. Your wallet signs that exact payment, and the answer appears with what you paid, which miner answered, and whether its proof checked out. Validators check the answer first: if they reject it, nothing is charged.

You pay for the full answer length you chose, even when the answer is shorter, so pick the shortest length that fits. One question runs at a time.

**How long an answer takes.** Answers don't stream yet: the page shows the whole answer once validators have checked it. Measured on the testnet in December 2026, asked from a home miner and answered on a 12-core workstation:

| Question | Model | Answer | Time |
|---|---|---|---|
| A one-line puzzle | Qwen3-8B | 12 tokens | 3 s |
| Summarize an email into bullet points | Qwen3-8B | ~165 tokens | 20–24 s |
| The same email | gpt-oss-120b | 100 tokens | 30 s |

Getting a price takes about half a second. gpt-oss-120b reasons before it answers, so give it the Medium length or longer, or the answer may be cut off.

### Spending limits

Open **Spending limits** under the Ask box to set:

| Limit | Default | What it does |
|---|---|---|
| Most per question | 100 HRH | The wallet won't sign a quote above this |
| Most per 24 hours | 500 HRH | The total of everything you paid in the last 24 hours, counted on a rolling window |

The limits are checked when you ask for a price and again when you pay, so lowering a limit also blocks a quote you already have. They are saved in the volume (`/data/ask.json`) and survive restarts and updates. Set a limit to 0 to stop all spending.

Only the amounts you spend are written to disk (`/data/ask_spend.jsonl`, to enforce the daily limit). Your questions and answers are kept in memory for the page and are gone when the miner restarts.

The Ask box pays with the payout key. If you set `MINER_ADDRESS` to an address from another wallet, the box asks you for that wallet file instead. You can provide it in three ways:

- **Browse this miner's files.** The page lists folders on the miner itself, so this also works on a machine with no screen: open the dashboard through an SSH tunnel (`ssh -L 8765:127.0.0.1:8765 your-miner`). In Docker the list shows the container, so mount the file in first (`-v ~/keys/wallet.json:/keys/wallet.json:ro`).
- **Choose from this computer.** This opens your browser's file dialog. The miner keeps the key in memory until it restarts. If you tick *Remember*, it also saves a copy in its data folder that only you can read. An encrypted file stays encrypted in that copy, and on mainnet the miner won't save an unencrypted one.
- **Set `ASK_WALLET=/path/to/wallet.json`.** This needs no page at all.

The file must hold the payout address's key. If the file is encrypted, the page asks for its passphrase. The passphrase is never saved, so the page asks again after each restart unless `HARUHI_PASSPHRASE_FILE` holds it. Add `-e ASK=0` to the start command to turn the Ask box off entirely.

## Send coins to another wallet

Under the payout wallet, the **Send coins** box moves coins from your payout address to any other address: a wallet of your own, an exchange, or someone else's.

1. Paste the address, type the amount in HRH (or press **Max** to send everything except the fee), and add a memo if the receiver asks for one, such as an exchange's deposit tag. The memo is up to 64 characters and is public on the chain.
2. Press **Review**. The page shows the amount, the fee, the total that leaves your wallet and what is left. Nothing is signed yet.
3. Press **Send now**. Your wallet signs exactly what you reviewed. The transfer goes into the next block, and the page links it on the block explorer.

A transfer can't be undone, so check the address. Each one burns the chain's small fee (0.00001 HRH). The page checks that the address belongs to the network your miner is on. It refuses an address it can't read, your own address, and an amount above what your wallet holds, counting payments already on their way out.

Sends are signed with the same key as the Ask box: if the Ask box can pay, the Send box can send. They don't count against the spending limits: those only cap questions. A send is refused while a question is running, because that question's payment holds your wallet's next transaction. `-e ASK=0` turns sending off too.

## Use Haruhi from your own code and apps

Anything that talks to the OpenAI API (the `openai` libraries, chat apps, editor plugins) can use the Haruhi network through a small endpoint on your own computer. It pays for each request from your wallet: there is no account, no API key from anyone, and nobody holds coins for you.

Start it next to your miner, with the same volume (your wallet stays there):

```sh
docker run -d --name haruhi-proxy --restart unless-stopped -p 127.0.0.1:8402:8402 \
  -v haruhi-miner:/data ghcr.io/haruhi-io/haruhi-miner:testnet \
  python -m wallet proxy --wallet /data/wallet.json --label miner --host 0.0.0.0 \
  --max-coins 5 --budget-coins 100
docker logs haruhi-proxy        # shows the base URL and your local API key
```

Then point your tool at it:

| Setting | Value |
|---|---|
| Base URL | `http://localhost:8402/v1` |
| API key | the `hrh-local-…` key from `docker logs haruhi-proxy` (kept in the volume, so it stays the same) |
| Model | a model id from `GET /v1/models`, or `pouw-auto` for the largest one within your limit |

Many tools read these from the environment: `OPENAI_BASE_URL=http://localhost:8402/v1` and `OPENAI_API_KEY=hrh-local-…`.

Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8402/v1", api_key="hrh-local-...")
reply = client.chat.completions.create(
    model="pouw-cpu-8b",
    messages=[{"role": "user", "content": "Summarize proof of useful work in one sentence."}],
    max_tokens=120,
)
print(reply.choices[0].message.content)
print(reply.model_extra["pouw"]["charged_atoms"])   # what it cost, in atoms (1 HRH = 100,000,000)
```

JavaScript (`npm install openai`):

```js
import OpenAI from "openai";
const client = new OpenAI({ baseURL: "http://localhost:8402/v1", apiKey: "hrh-local-..." });
const reply = await client.chat.completions.create({
  model: "pouw-cpu-8b",
  messages: [{ role: "user", content: "Name three uses for a spare CPU." }],
  max_tokens: 120,
});
console.log(reply.choices[0].message.content);
```

curl:

```sh
curl http://localhost:8402/v1/chat/completions -H "Authorization: Bearer hrh-local-..." \
  -H "Content-Type: application/json" \
  -d '{"model": "pouw-auto", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 60}'
```

**Limits that protect your coins:**

| Option | What it does |
|---|---|
| `--max-coins` | Required. The most one request may cost; the wallet refuses to sign above it |
| `--budget-coins` | The most to spend in all until the proxy restarts |
| `--max-tokens-cap` | The longest answer a request may ask for (default 1024). You pay for the length asked, so tools that ask for long answers cost more |
| `--model` | The model to use when a tool asks for one the network doesn't have, such as `gpt-4o` (default `pouw-auto`) |
| `--save-dir` | Keep each job and answer, to `python -m wallet dispute` one later |

Each request is checked the same way as on the Ask page: the price, the job and the answer's proof. A request that fails the price check is never paid. Validators check every answer, and a rejected answer costs nothing. The answer carries a `pouw` object with the miner, the price and the payment, and the response header `X-Haruhi-Verified` says whether its proof checked out.

**Keep it private.** Leave the `-p 127.0.0.1:…` part as it is: the proxy spends your coins. It also needs its key, and it refuses requests from web pages, so a site you visit can't use it.

**Tools, JSON and embeddings.** `tools` work the OpenAI way: the answer carries `tool_calls`, and validators check that each call names one of your tools and matches its parameter schema (`tool_choice` may be `auto` or `none`). A tool answer arrives in one piece, even with `stream: true`. `response_format: {"type": "json_object"}` makes the miner's sampler write only valid JSON; with `json_schema`, validators also reject answers that don't match the schema. `POST /v1/embeddings` with `model: "nomic-embed-text-v1.5"` returns unit-length vectors (`--embed-model` changes the default).

**What it doesn't do yet.** No images, no `n` above 1, and no forcing one particular tool. Requests are answered one at a time, because the chain runs one job per paying address; a question from the Ask page at the same moment waits its turn or is refused.

**No coins yet?** On the test network, the [faucet](https://haruhi.io/faucet) sends a few test coins to any `testhrh1…` address once a day.

Without Docker, with this repository installed (see *Without Docker*), it is `python -m wallet proxy --label <your label> --max-coins 5`. To skip the endpoint and pay from Python directly, use `pay_and_run` in `wallet/selfpay.py`; `python -m wallet pay "question"` does the same from the command line.

## Keep your coins

Your wallet's private key lives in the `haruhi-miner` Docker volume. Back it up:

```sh
docker cp haruhi-miner:/data/wallet.json ./haruhi-wallet-backup.json
```

**This is a hot wallet.** Its key sits on a computer that is online all day, running a web page that can show the seed phrase. That's fine for collecting rewards and paying for questions, but don't keep savings in it. For coins you want to keep, make a cold address with `haruhi-wallet cold` from the [Haruhi wallet](https://github.com/haruhi-io/haruhi-wallet) on a computer that stays offline. Then move coins there with **Send coins**, or have rewards paid straight to it (below).

If you'd rather be paid to an address you already have (for example from the [Haruhi wallet](https://github.com/haruhi-io/haruhi-wallet)), add `-e MINER_ADDRESS=<your address>` to the command. Then the volume only holds your miner key. The Ask and Send boxes spend from the payout address, so they would need its key on this computer. If that address is cold, don't give them its wallet file. Leave them off with `-e ASK=0`, or keep the built-in hot wallet and move coins to cold storage from time to time.

### Encrypting your keys

By default the volume holds your keys in plain files: anyone who can read it can spend your coins. To encrypt them, put a passphrase (8 characters or more) in a file in a folder only you can read, mount that folder, and encrypt both files once:

```sh
mkdir -p ~/haruhi-secret && chmod 700 ~/haruhi-secret
printf '%s' 'your long passphrase' > ~/haruhi-secret/passphrase && chmod 600 ~/haruhi-secret/passphrase
docker exec -i haruhi-miner python -m wallet encrypt --wallet /data/wallet.json --new-passphrase-file /dev/stdin < ~/haruhi-secret/passphrase
docker exec -i haruhi-miner python -m wallet encrypt --file /data/node.json --new-passphrase-file /dev/stdin < ~/haruhi-secret/passphrase
```

From then on, start the miner with the folder mounted and the passphrase file named, by adding `-v ~/haruhi-secret:/run/haruhi-secret:ro -e HARUHI_PASSPHRASE_FILE=/run/haruhi-secret/passphrase` to the `docker run` command (the compose file has the same two lines, commented out). Without them the miner stops at start with "is encrypted". Keep a copy of the passphrase offline: the backup above is useless without it, and the seed phrase is the only other way back in.

## Settings

Add any of these to the `docker run` command as `-e NAME=value`. The model, threads, batch slots and RAM can also be set on the dashboard, and what you save there wins over these:

| Setting | Default | What it does |
|---|---|---|
| `MODEL_ID` | tinyllama-1.1b-q4 | Set to `pouw-cpu-8b` to serve Qwen3-8B: needs 10 GB free RAM and a 5 GB download, and earns 3× per token. Or `gpt-oss-120b`: needs ~70 GB free RAM and a 63 GB download, and earns 11× per token |
| `N_PARALLEL` | 4 | Requests answered at the same time. More uses more RAM and earns more when the network is busy |
| `N_THREADS` | all cores | CPU threads to use. Lower it to leave room for other work |
| `PRICE_ATOMS_PER_1K` | 25000 | Your asking price per 1,000 tokens. The cheapest miner gets the request |
| `MINER_ADDRESS` | (new wallet) | Pay rewards to this address |
| `MINER_RAM_GB` | detected | RAM to advertise. Can only lower the detected amount |
| `DASHBOARD` | 1 | Set to 0 to turn the dashboard off |
| `ASK` | 1 | Set to 0 to turn the Ask box (paying for questions from this wallet) off |
| `ASK_WALLET` | (empty) | Wallet file holding the payout key, for the Ask box when `MINER_ADDRESS` comes from another wallet. You can also pick the file on the dashboard |
| `ASK_ACCEPT_TERMS` | (empty) | A gateway's terms version you have read and accept, so the Ask box doesn't ask you to type `I agree` for it. Only matters on a gateway that requires terms |

## Check your balance

```sh
curl https://gateway.haruhi.io/chain/wallet/balance/<your address>
```

## Stop or update

```sh
docker stop haruhi-miner && docker rm haruhi-miner     # stop (keeps your volume)
docker pull ghcr.io/haruhi-io/haruhi-miner:testnet      # update, then run the start command again
```

The image tag names the network: `:testnet` is the testnet and `:mainnet` will be mainnet. Updating never moves a miner from one to the other. If your start command still says `:latest`, it keeps working: `:latest` is the testnet image and always will be. Switch it to `:testnet` the next time you update.

When mainnet starts, moving over is a step you take yourself. Nothing switches automatically, and the testnet keeps running. To move, start a second container from `:mainnet` with its own volume and a mainnet payout address (`haruhi1…`). Don't reuse the testnet volume: its wallet is a testnet wallet, and a mainnet miner refuses to open it. The steps will be in the launch announcement.

## Without Docker

With Python 3.11 or newer, from this folder:

```sh
pip install -r requirements.txt
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python -m miner.launch --gateway https://gateway.haruhi.io,https://gateway2.haruhi.io
```

Keys and the wallet go to `data/miner/`, and the model goes to `models/`. The dashboard is at http://127.0.0.1:8765/.

### Without Docker on Windows

The prebuilt Windows `llama-cpp-python` from the index above uses AVX-512 instructions. On a CPU without AVX-512, which includes AMD Ryzen before the 7000 series and most Intel desktop and laptop chips, the miner stops while loading the model with `failed to load GGUF: [WinError -1073741795] Windows Error 0xc000001d`. Build `llama-cpp-python` on your own machine instead:

1. Install [Build Tools for Visual Studio](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with the **Desktop development with C++** workload, and [CMake](https://cmake.org/download/).
2. Turn on long file paths. Some files in the `llama-cpp-python` source have paths longer than Windows allows by default, and without this step the install fails with `No such file or directory` and a hint about long paths. In PowerShell run as administrator:

   ```powershell
   New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
   ```

3. Open **x64 Native Tools Command Prompt for VS** from the Start menu, go to this folder, and run:

   ```bat
   pip install -r requirements.txt
   set "CMAKE_ARGS=-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF"
   pip install --no-binary llama-cpp-python --no-cache-dir llama-cpp-python
   python -m miner.launch --gateway https://gateway.haruhi.io,https://gateway2.haruhi.io
   ```

   The build takes several minutes. These flags suit any CPU with AVX2 (Intel Haswell or newer, any AMD Ryzen). To check yours, look up its model name, shown under **Settings > System > About**.

## Judge other miners' work

Every answer is checked by a small panel drawn from the miners themselves. Your miner can be one of them:

- **It judges by default** when its payout key is on your machine (the usual setup). `-e VALIDATE=0` turns it off.
- **The chain only draws miners with recent work and a deposit** of at least 100 HRH. Without one, your miner is never drawn; it still mines and earns as usual.
- **Lock the deposit on your dashboard:** the **Judging others' work** card shows your deposit, and **Lock as deposit** locks coins from your payout wallet. From a terminal: `docker exec haruhi-miner python -m wallet bond --wallet /data/wallet.json --label miner --coins 100 --chain https://gateway.haruhi.io/chain` (run `python -m wallet list --wallet /data/wallet.json` for your label).
- **What you earn:** 5% of each block's reward goes to the judges, split by the votes they cast in it.
- **What you risk:** signing two different votes on one job loses the whole deposit; approving an answer that a larger audit panel later rejects loses half.
- **Getting it back:** **Withdraw** starts a waiting period of 10,080 blocks (about 7 days), so a bad vote can still be caught, then the coins return to your wallet.
- **Limits:** nobody does more than 10% of the judging, and nobody judges their own work.

**In plain terms: today the founder's machines do most of the judging.** While fewer than three miners hold a deposit, three validators of ours fill the panel. That share is published, and it shrinks as more miners join. Full design: [validators.md](https://github.com/haruhi-io/haruhi-node/blob/main/docs/validators.md).

## How it works

Your miner connects out to the gateway and asks for work, so nothing needs to reach your computer. Each request is signed with your miner key. When a job comes, it runs on your CPU (the model runs in [llama.cpp](https://github.com/ggml-org/llama.cpp); this program fetches jobs, signs results and holds your wallet). Validators check the answer, and the work goes into the next block. Each block's reward (one per minute at most) is split among the miners who did its work, by tokens produced.


## Questions

Ask on the [Haruhi Discord](https://discord.gg/3xyjzrzSRB). It's also where testnet resets and updates are announced.

## About this repository

This is the miner's code, published so you can read what you run. A sync script copies it from the Haruhi node repository. Please open issues here. Pull requests against the copied folders will be overwritten on the next sync.

Keys, addresses, seed phrases, wallet files and signed transfers aren't in this repository. They come from the [Haruhi wallet](https://github.com/haruhi-io/haruhi-wallet) release named in `requirements.txt`, pinned by its SHA-256, so the miner signs with exactly the code published there.

License: Apache 2.0.
