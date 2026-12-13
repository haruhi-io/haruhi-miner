# Haruhi miner

Mine [Haruhi](https://haruhi.io) by answering AI requests with your computer's CPU and RAM. Each block's work is real inference (proof of useful work), not empty hashing. You don't need a graphics card, and you don't need to open any ports on your router.

**Testnet only for now. Testnet coins are worthless,** and the network may be reset.

## What you need

- A 64-bit CPU from roughly 2013 or later (Intel Haswell or newer, any AMD Ryzen).
- 4 GB of free RAM for the default model (TinyLlama 1.1B), and about 1 GB of disk.
- Docker: [Docker Desktop](https://www.docker.com/products/docker-desktop/) on Windows or macOS, or Docker Engine on Linux.

## Start mining

```sh
docker run -d --name haruhi-miner --restart unless-stopped \
  -p 127.0.0.1:8765:8765 \
  -v haruhi-miner:/data \
  ghcr.io/haruhi-io/haruhi-miner:latest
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

## On Windows

The miner runs in Docker Desktop on 64-bit Intel or AMD Windows PCs (the image is x64 only, so Arm-based Windows PCs aren't supported).

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) with its default WSL 2 backend, start it, and wait until it says the engine is running. In its settings, turn on **Start Docker Desktop when you sign in**: the miner only runs while Docker Desktop does.
2. Open PowerShell and run the start command on one line. PowerShell doesn't understand the `\` line breaks above:

   ```powershell
   docker run -d --name haruhi-miner --restart unless-stopped -p 127.0.0.1:8765:8765 -v haruhi-miner:/data ghcr.io/haruhi-io/haruhi-miner:latest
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

Open **http://127.0.0.1:8765** in a browser on the same computer. It shows whether you're connected, your model, jobs done, coins earned and your payout address. It can also show your wallet's seed phrase for backup, and has sliders for CPU threads, batch slots and the RAM you offer. Settings are saved in the volume and apply when you press **Restart miner**.

The `-p 127.0.0.1:…` part keeps the dashboard private to your computer. Don't change it to `-p 8765:8765`: that would let other machines on your network open it, and the page can show your seed phrase.

## Keep your coins

Your wallet's private key lives in the `haruhi-miner` Docker volume. Back it up:

```sh
docker cp haruhi-miner:/data/wallet.json ./haruhi-wallet-backup.json
```

If you'd rather be paid to an address you already have (for example from the [Haruhi wallet](https://github.com/haruhi-io/haruhi-wallet)), add `-e MINER_ADDRESS=<your address>` to the command. Then the volume only holds your miner key.

## Settings

Add any of these to the `docker run` command as `-e NAME=value`. Threads, batch slots and RAM can also be set on the dashboard, and what you save there wins over these:

| Setting | Default | What it does |
|---|---|---|
| `MODEL_ID` | tinyllama-1.1b-q4 | Set to `pouw-cpu-8b` to serve Qwen3-8B: needs 10 GB free RAM and a 5 GB download, and earns 3× per token. Or `gpt-oss-120b`: needs ~70 GB free RAM and a 63 GB download, and earns 11× per token |
| `N_PARALLEL` | 4 | Requests answered at the same time. More uses more RAM and earns more when the network is busy |
| `N_THREADS` | all cores | CPU threads to use. Lower it to leave room for other work |
| `PRICE_ATOMS_PER_1K` | 25000 | Your asking price per 1,000 tokens. The cheapest miner gets the request |
| `MINER_ADDRESS` | (new wallet) | Pay rewards to this address |
| `MINER_RAM_GB` | detected | RAM to advertise. Can only lower the detected amount |
| `DASHBOARD` | 1 | Set to 0 to turn the dashboard off |

## Check your balance

```sh
curl https://gateway.haruhi.io/chain/wallet/balance/<your address>
```

## Stop or update

```sh
docker stop haruhi-miner && docker rm haruhi-miner     # stop (keeps your volume)
docker pull ghcr.io/haruhi-io/haruhi-miner:latest      # update, then run the start command again
```

## Without Docker

With Python 3.11 or newer, from this folder:

```sh
pip install -r requirements.txt
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python -m miner.launch --gateway https://gateway.haruhi.io
```

Keys and the wallet go to `data/miner/`, and the model goes to `models/`.

## How it works

Your miner connects out to the gateway and asks for work, so nothing needs to reach your computer. Each request is signed with your miner key. When a job comes, it runs on your CPU (the model runs in [llama.cpp](https://github.com/ggml-org/llama.cpp); this program fetches jobs, signs results and holds your wallet). Validators check the answer, and the work goes into the next block. Each block's reward (one per minute at most) is split among the miners who did its work, by tokens produced.

At launch the founder's machine does most of the mining and most of the judging. That share is published, and it shrinks as more miners join.

## About this repository

This is the miner's code, published so you can read what you run. It is copied from the Haruhi node repository by a sync script, so please open issues here rather than pull requests against the copied folders.

License: Apache 2.0.
