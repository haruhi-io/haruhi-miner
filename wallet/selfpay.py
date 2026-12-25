"""Pay a miner for one inference job from your own wallet (self-pay).

The gateway proposes a transfer; this module checks it against what you
asked for before signing anything:

* the coins come from your address and go to some other valid address;
* the job is your prompt, model, temperature and max_tokens, and the
  `job_commitment` in the transfer is that job's hash, so the payment can
  only ever pay for it;
* the total (to the miner + burned) is within your limit.

Only then is it signed and sent back. See gateway/selfpay.py for the gateway
side and docs/pouw.md "Paying with your own coins".

After the answer comes back, `verify_answer` checks it without trusting the
gateway: the text hashes to what the miner signed for this job, and the votes
are signed by validators the chain drew for it.
`pay_and_run` takes several gateways and moves on when one is down.

The wallet also keeps the gateway from steering who handles the job:

* it picks the job id and checks the job's `seed_height` is the chain tip,
  and the validators are drawn from those two, so the gateway can't re-roll;
* with `pick_miner` (always on for sealed prompts) it picks the miner too,
  drawn by work on chain from the miners serving the model (`rank_miners`).
  A gateway that mines gets your prompt only as often as its share of the
  network's recent work, the same as any other miner.

If validators pass junk, `dispute` shows the job to an audit panel; a panel
that rejects it costs those validators half their deposit, half of it paid
to you.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from proto.chat import ChatError, decode_output, job_prompt, parse_chat, read_tool_output
from proto.schemas import (
    DEFAULT_JOB_KIND, ChatMessage, InferenceJob, JobResult, canonical_job_params, job_accepted,
)
from proto.signing import miner_id_of, result_message, validator_address, verify, vote_message
from proto.units import hrh
from haruhi_wallet.address import is_valid_address
from haruhi_wallet.keys import Keypair
from haruhi_wallet.tx import TransferTx, build_signed_transfer

AUTO_MODELS = {None, "", "pouw-auto"}


# An answer may take minutes; a gateway that is off should be given up on quickly.
PAY_TIMEOUT = httpx.Timeout(300.0, connect=10.0)


class SelfPayRefused(ValueError):
    """The gateway's payment request doesn't match what was asked for; nothing was signed."""


def _kind(embed_input: Any) -> str:
    return "embed" if embed_input is not None else DEFAULT_JOB_KIND


def wanted_prompt(messages: Any = None, *, tools: Any = None, tool_choice: Any = None,
                  response_format: Any = None, embed_input: Any = None) -> str:
    """The prompt this wallet asks for (proto/chat.py), built the way the
    gateway and miner build it. SelfPayRefused if it can't be a job."""
    msgs = [m.model_dump(exclude_none=True) if isinstance(m, ChatMessage) else m for m in messages or []]
    try:
        return job_prompt(_kind(embed_input), messages=msgs, tools=tools, tool_choice=tool_choice,
                          response_format=response_format, embed_input=embed_input)
    except ChatError as exc:
        raise SelfPayRefused(f"not sending: {exc}") from exc


def check_request(
    prepared: dict[str, Any],
    *,
    address: str,
    messages: list[dict[str, str]] | list[ChatMessage] | None = None,
    model: str | None,
    max_tokens: int,
    temperature: float,
    max_atoms: int,
    job_id: str | None = None,
    tip_height: int | None = None,
    miner_address: str | None = None,
    tools: Any = None,
    tool_choice: Any = None,
    response_format: Any = None,
    embed_input: Any = None,
) -> dict[str, Any]:
    """Return the payment request if it is safe to sign, else raise SelfPayRefused.
    `tools`, `tool_choice`, `response_format`: as sent (chat jobs);
    `embed_input`: the texts of an embedding job, which then has no messages.
    `job_id`: the id this wallet chose in `prepare` (it seeds the validator draw).
    `tip_height`: the chain tip this wallet read and sent as the job's seed
    block; the job must use exactly it. `miner_address`: the miner this
    wallet chose."""
    pay = prepared.get("payment") or {}
    job = prepared.get("job") or {}
    want = wanted_prompt(messages, tools=tools, tool_choice=tool_choice, response_format=response_format,
                         embed_input=embed_input)

    def refuse(why: str) -> None:
        raise SelfPayRefused(f"not signing: {why}")

    if pay.get("from_address") != address:
        refuse(f"payment would come from {pay.get('from_address')!r}, not your address {address!r}")
    to = pay.get("to_address", "")
    if not is_valid_address(to) or to == address:
        refuse(f"payment goes to an invalid address {to!r}")
    if miner_address and to != miner_address:
        refuse(f"payment goes to {to!r}, not the miner this wallet chose ({miner_address!r})")
    seed = int(job.get("seed_height", -1))
    if tip_height is not None and seed != tip_height:
        refuse(f"the job draws its validators from block {seed}, not the block this wallet named ({tip_height})")
    sealed = bool(job.get("prompt_sha256"))
    if sealed:
        from proto.sealing import enc_key_ok, prompt_sha256

        if job["prompt_sha256"] != prompt_sha256(want):
            refuse("the job's prompt hash is not your request's")
        keys = prepared.get("miner_keys") or {}
        if miner_id_of(keys.get("node_pubkey", "")) != prepared.get("miner_id") or not enc_key_ok(
                keys.get("node_pubkey", ""), keys.get("enc_pubkey", ""), keys.get("enc_sig", "")):
            refuse("the miner's encryption key isn't signed by that miner")
    elif job.get("prompt") != want:
        refuse("the job's prompt is not the request you sent")
    if int(job.get("max_tokens", -1)) != int(max_tokens):
        refuse(f"the job allows {job.get('max_tokens')} tokens; you asked for {max_tokens}")
    if float(job.get("temperature", -1)) != float(temperature):
        refuse(f"the job's temperature is {job.get('temperature')}; you asked for {temperature}")
    if model not in AUTO_MODELS and job.get("model_id") != model:
        refuse(f"the job runs {job.get('model_id')!r}; you asked for {model!r}")
    if job.get("job_id") != prepared.get("job_id"):
        refuse("job ids disagree")
    if job_id is not None and job.get("job_id") != job_id:
        refuse("the gateway replaced the job id this wallet chose")
    kind = job.get("job_kind", "text")
    if kind != _kind(embed_input):
        refuse(f"the job is a {kind!r} job; you asked for {_kind(embed_input)!r}")
    try:
        kind_params = canonical_job_params(job.get("params", {}))
    except (TypeError, ValueError) as exc:
        refuse(str(exc))
    if not job_accepted(kind, kind_params):
        refuse(f"this network only accepts text and embed jobs with no params, not {kind!r} with {kind_params}")
    commitment = InferenceJob(
        job_id=job["job_id"],
        job_kind=kind,
        params=kind_params,
        model_id=job["model_id"],
        prompt=job.get("prompt", ""),
        prompt_sha256=job.get("prompt_sha256", ""),
        temperature=job["temperature"],
        max_tokens=job["max_tokens"],
        seed_height=seed,
        sample_seed=int(job.get("sample_seed", -1)),
    ).commitment()
    if pay.get("job_commitment") != commitment or prepared.get("job_commitment") != commitment:
        refuse("job_commitment is not the hash of this job")
    atoms, fee = int(pay.get("atoms", 0)), int(pay.get("fee_atoms", 0))
    if atoms <= 0 or fee < 0:
        refuse("amounts are not positive")
    if atoms + fee > max_atoms:
        refuse(f"it costs {hrh(atoms + fee)}; your limit is {hrh(max_atoms)}")
    return pay


def sign_request(pay: dict[str, Any], keypair: Keypair) -> TransferTx:
    return build_signed_transfer(
        keypair=keypair,
        from_address=pay["from_address"],
        to_address=pay["to_address"],
        atoms=int(pay["atoms"]),
        fee_atoms=int(pay["fee_atoms"]),
        nonce=int(pay["nonce"]),
        job_commitment=pay["job_commitment"],
    )


def verify_answer(completion: dict[str, Any], job_commitment: str, chain_url: str | None = None,
                  client: httpx.Client | None = None, seed_height: int | None = None,
                  job_kind: str = DEFAULT_JOB_KIND) -> list[str]:
    """Problems with an answer's proof ([] = verified). With `chain_url`, also
    checks the voters are the committee the chain drew for this job.
    `seed_height`: the seed block of the job you signed for. `job_kind`: the
    kind you signed for; the miner's receipt must name the same one."""
    from proto.signing import bind_seed

    p = (completion.get("pouw") or {}).get("proof")
    if not p:
        return ["the answer carries no signed proof (this network doesn't require signed work yet)"]
    problems: list[str] = []
    if seed_height is not None and int(p["seed_height"]) != int(seed_height):
        problems.append("the validators were drawn from a different block than the job named")
    if bind_seed(str(p.get("job_inner", "")), int(p["seed_height"])) != p["job_commitment"]:
        problems.append("the job commitment does not name the proof's seed block")
    # The signed text: for a tool job the message was decoded from it.
    message = (completion.get("choices") or [{}])[0].get("message") or {}
    text = completion["pouw"].get("output_text")
    if text is None:
        text = message.get("content") or ""
    if JobResult.hash_output(text) != p["output_hash"]:
        problems.append("the answer text is not what the miner signed")
    elif job_kind == "text" and not message_matches(message, text):
        problems.append("the answer text is not what the miner signed (the message shown differs from it)")
    if p["job_commitment"] != job_commitment:
        problems.append("the proof is for a different job")
    if p.get("job_kind", job_kind) != job_kind:
        problems.append(f"the miner signed for a {p.get('job_kind')!r} job, not {job_kind!r}")
    msg = result_message(job_id=completion["pouw"]["job_id"], job_commitment=p["job_commitment"],
                         job_kind=job_kind,
                         model_id=p["model_id"], output_hash=p["output_hash"],
                         tokens_generated=p["tokens_generated"], payout_address=p["payout_address"],
                         trace_root=p.get("trace_root") or "", trace_len=int(p.get("trace_len") or 0))
    if completion["pouw"].get("miner_id") != miner_id_of(p["miner_pubkey"]) or not verify(
            p["miner_pubkey"], msg, p["miner_sig"]):
        problems.append("the miner's signature doesn't verify")
    accepts, voters = 0, []
    for v in p["votes"]:
        vmsg = vote_message(job_id=completion["pouw"]["job_id"], job_commitment=p["job_commitment"],
                            output_hash=p["output_hash"], accept=v["accept"],
                            seed_height=int(p["seed_height"]))
        try:
            same = validator_address(v["validator_pubkey"]) == v["validator_id"]
        except ValueError:
            same = False
        if not same or not verify(v["validator_pubkey"], vmsg, v["signature"]):
            problems.append(f"bad vote signature from {v['validator_id']}")
            continue
        voters.append(v["validator_id"])
        accepts += 1 if v["accept"] else 0
    if len(set(voters)) != len(voters):
        problems.append("a validator voted twice")
    quorum = 2
    if chain_url:
        own = client is None
        client = client or httpx.Client(timeout=10.0)
        try:
            r = client.get(f"{chain_url.rstrip('/')}/work/committee", params={
                "job_commitment": p["job_commitment"], "payout_address": p["payout_address"],
                "seed_height": p["seed_height"]})
            c = (r.json() or {}).get("committee") if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            c = None
        finally:
            if own:
                client.close()
        if c is None:
            problems.append("couldn't get this job's committee from the chain to compare")
        else:
            quorum = int(c["quorum"])
            strangers = [a for a in voters if a not in c["candidates"]]
            if strangers:
                problems.append(f"votes from validators the chain didn't draw: {strangers}")
    if accepts < quorum:
        problems.append(f"only {accepts} validators accepted; {quorum} needed")
    return problems


def message_matches(message: dict[str, Any], signed: str) -> bool:
    """Whether a chat answer's message says what the signed text says: the
    text itself, or for a tool job what it decodes to (proto/chat.py)."""
    if message.get("content") == signed and not message.get("tool_calls"):
        return True  # as signed (a tool job passed on undecoded: the gateway couldn't read a sealed prompt)
    doc = read_tool_output(signed)
    if doc is None:
        return False
    content, calls = doc
    shown = [(c.get("id"), (c.get("function") or {}).get("name"), (c.get("function") or {}).get("arguments"))
             for c in message.get("tool_calls") or []]
    return ((message.get("content") or "") == content
            and shown == [(c.get("id"), c.get("name"), c.get("arguments")) for c in calls])


class GatewayError(RuntimeError):
    def __init__(self, status: int, body: Any) -> None:
        detail = body.get("detail", body) if isinstance(body, dict) else body
        msg = detail.get("message", detail) if isinstance(detail, dict) else detail
        super().__init__(f"gateway answered {status}: {msg}")
        self.status = status
        self.body = body


def _post(client: httpx.Client, url: str, payload: dict[str, Any]) -> dict[str, Any]:
    resp = client.post(url, json=payload)
    try:
        body = resp.json()
    except ValueError:
        body = resp.text
    if resp.status_code >= 400:
        raise GatewayError(resp.status_code, body)
    return body


def prepare(
    gateway: str,
    *,
    address: str,
    messages: list[dict[str, str]] | None = None,
    model: str | None = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
    max_atoms: int | None = None,
    priority_atoms: int = 0,
    client: httpx.Client | None = None,
    seal: bool = False,
    job_id: str | None = None,
    miner_address: str = "",
    seed_height: int | None = None,
    accept_terms: str = "",
    tools: Any = None,
    tool_choice: Any = None,
    response_format: Any = None,
    embed_input: Any = None,
) -> dict[str, Any]:
    """Step 1: ask the gateway for a job and the payment it needs. With
    `seal`, the gateway gets only the prompt's hash (proto/sealing.py).
    `miner_address`: the miner this wallet chose (`rank_miners`).
    `accept_terms`: the gateway's terms version the person accepted
    (wallet/terms.py); a gateway that requires terms answers 428 without it."""
    import uuid

    payload: dict[str, Any] = {
        "payer_address": address, "max_tokens": max_tokens,
        "temperature": temperature, "priority_atoms": priority_atoms,
        # Ours, so the gateway can't steer the validator draw.
        "job_id": job_id or uuid.uuid4().hex,
    }
    if miner_address:
        payload["miner_address"] = miner_address
    if accept_terms:
        payload["accept_terms"] = accept_terms
    if seed_height is not None:
        payload["seed_height"] = seed_height  # the tip we read: no choice of draw left to the gateway
    want = wanted_prompt(messages, tools=tools, tool_choice=tool_choice, response_format=response_format,
                         embed_input=embed_input)
    payload["job_kind"] = _kind(embed_input)
    if seal:
        from proto.sealing import prompt_sha256

        payload["prompt_sha256"] = prompt_sha256(want)
    elif embed_input is not None:
        payload["input"] = embed_input
    else:
        payload["messages"] = [m.model_dump(exclude_none=True) if isinstance(m, ChatMessage) else m
                               for m in messages]
        for key, value in (("tools", tools), ("tool_choice", tool_choice), ("response_format", response_format)):
            if value is not None:
                payload[key] = value
    if model:
        payload["model"] = model
    if max_atoms is not None:
        payload["max_price_atoms"] = max_atoms
    own = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        out = _post(client, f"{gateway.rstrip('/')}/v1/jobs", payload)
        out["_requested_job_id"] = payload["job_id"]
        return out
    finally:
        if own:
            client.close()


def sealed_fields(prepared: dict[str, Any], messages: list[dict[str, str]] | None = None,
                  **request: Any) -> dict[str, str]:
    """The prompt encrypted for the chosen miner (after check_request passed).
    `request`: tools, tool_choice, response_format or embed_input, as sent."""
    from proto.sealing import encrypt_prompt, seal

    ct, k = encrypt_prompt(wanted_prompt(messages, **request))
    return {"sealed_prompt": ct, "prompt_key": seal(prepared["miner_keys"]["enc_pubkey"], k)}


def run(gateway: str, job_id: str, tx: TransferTx | None, client: httpx.Client | None = None,
        sealed: dict[str, str] | None = None, on_text=None) -> dict[str, Any]:
    """Step 2: hand over the signed payment (and a sealed prompt) and get the
    answer. `tx` is None for a bootstrap job, which has no payment. With
    `on_text(piece)` the answer is streamed: each piece is passed on as the
    miner writes it, before anyone has judged it; the return value is the
    final completion, as without streaming."""
    own = client is None
    client = client or httpx.Client(timeout=300.0)
    url = f"{gateway.rstrip('/')}/v1/jobs/{job_id}/run"
    payload = {**({"payment": tx.model_dump()} if tx is not None else {}), **(sealed or {})}
    try:
        if on_text is None:
            return _post(client, url, payload)
        with client.stream("POST", url, json={**payload, "stream": True}) as resp:
            if not resp.headers.get("content-type", "").startswith("text/event-stream"):
                resp.read()
                try:
                    body = resp.json()
                except ValueError:
                    body = resp.text
                if resp.status_code >= 400:
                    raise GatewayError(resp.status_code, body)
                # A gateway that doesn't stream yet: the whole answer at once.
                text = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                if text:
                    on_text(text)
                return body
            return read_run_events(resp.iter_lines(), on_text)
    finally:
        if own:
            client.close()


def read_run_events(lines, on_text) -> dict[str, Any]:
    """The completion from a streamed `/run` (server-sent events), passing
    each `text` piece to `on_text`. Raises GatewayError for an `error` event
    or a stream that ends without a completion."""
    event, data = "", []
    for line in lines:
        if line.startswith(":"):
            continue  # keep-alive
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif line == "":
            if data:
                try:
                    body = json.loads("\n".join(data))
                except ValueError:
                    raise GatewayError(502, f"bad event from the gateway: {data[0][:200]}") from None
                if event == "text":
                    on_text(str(body.get("text", "")))
                elif event == "completion":
                    return body
                elif event == "error":
                    raise GatewayError(int(body.get("status") or 502), {"detail": body.get("detail")})
            event, data = "", []
    raise GatewayError(502, "the gateway's stream ended before the answer was complete; "
                            "if a payment was held, the chain releases it unless the job settled")


def chain_tip(chain_urls: list[str], client: httpx.Client) -> int | None:
    """The highest tip any of the given chain nodes reports (None if none answer)."""
    best: int | None = None
    for url in chain_urls:
        try:
            r = client.get(f"{url.rstrip('/')}/health")
            h = int(r.json()["height"]) if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            h = None
        if h is not None and (best is None or h > best):
            best = h
    return best


def first_chain(chain_urls: list[str], client: httpx.Client) -> tuple[str, int] | None:
    """The first of these chain nodes that answers, with its tip (None if none does)."""
    for url in chain_urls:
        tip = chain_tip([url], client)
        if tip is not None:
            return url, tip
    return None


def default_model(gateways: list[str], client: httpx.Client) -> str | None:
    """The default model of the first gateway that answers."""
    for gw in gateways:
        try:
            r = client.get(f"{gw.rstrip('/')}/v1/models")
            if r.status_code == 200:
                return r.json().get("default_model")
        except (httpx.HTTPError, ValueError):
            continue
    return None


def rank_miners(chain_url: str, gateways: list[str], model: str, job_id: str, client: httpx.Client,
                seal: bool = False) -> list[str]:
    """Payout addresses of miners serving `model`, in the order this wallet
    will try them: a draw weighted by each miner's recent work on chain,
    seeded by the chain tip and this job's id. Miners with no work on chain
    are left out (anyone can list an offer; work can't be faked for free)."""
    from proto.capacity import offer_serves
    from proto.draw import weighted_rank

    pool = client.get(f"{chain_url.rstrip('/')}/work/pool")
    if pool.status_code != 200:
        raise SelfPayRefused("not signing: the chain node can't list miners' work (/work/pool)")
    pool = pool.json()
    serving: set[str] = set()
    for gw in gateways:
        try:
            offers = client.get(f"{gw.rstrip('/')}/v1/capacity").json().get("offers", [])
        except (httpx.HTTPError, ValueError):
            continue
        for o in offers:
            if not offer_serves(o.get("models") or [], model):  # sha256:<hex> matches by file hash
                continue
            if seal and not (o.get("enc_pubkey") and o.get("node_pubkey")):
                continue
            if o.get("payout_address"):
                serving.add(o["payout_address"])
    weights = {a: int(w) for a, w in (pool.get("weights") or {}).items() if a in serving and int(w) > 0}
    # The tip's draw seed, which its sealer can't grind (the hash from older nodes).
    return weighted_rank(weights, f"miner|{pool.get('seed') or pool['hash']}|{job_id}", len(weights))


def find_job_height(chain_url: str, job_id: str, client: httpx.Client, depth: int = 2000) -> int | None:
    """The height of the block that recorded `job_id`, among the last `depth` blocks."""
    r = client.get(f"{chain_url.rstrip('/')}/blocks", params={"limit": depth})
    if r.status_code != 200:
        return None
    for b in r.json().get("blocks", []):
        if any(e.get("job_id") == job_id for e in ((b.get("pouw") or {}).get("work") or [])):
            return int(b["height"])
    return None


def dispute(gateway: str, chain_url: str, record: dict[str, Any], beneficiary: str,
            client: httpx.Client | None = None) -> dict[str, Any]:
    """Ask an audit panel to re-judge a job you paid for (`record` is
    `pouw.record` from `pay_and_run`). If two thirds reject the answer, the
    validators that approved it lose half their deposit and `beneficiary`
    gets half of that. Costs nothing if the panel disagrees with you."""
    own = client is None
    client = client or httpx.Client(timeout=120.0)
    try:
        height = find_job_height(chain_url, record["job"]["job_id"], client)
        if height is None:
            raise SelfPayRefused("that job is not on the chain (yet); it is recorded with the next block")
        return _post(client, f"{gateway.rstrip('/')}/v1/disputes", {
            "job_height": height, "job": record["job"], "output_text": record["output_text"],
            "beneficiary": beneficiary, "proof": record.get("proof"), "miner_id": record.get("miner_id", "")})
    finally:
        if own:
            client.close()


def pay_and_run(
    gateway: str | list[str],
    *,
    keypair: Keypair,
    address: str,
    messages: list[dict[str, str]] | None = None,
    max_atoms: int,
    model: str | None = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
    priority_atoms: int = 0,
    confirm=None,
    client: httpx.Client | None = None,
    chain_url: str | list[str] | None = None,
    seal: bool = False,
    pick_miner: bool | None = None,
    max_miner_skips: int = 2,
    miner_address: str = "",
    accept_terms: str = "",
    on_text=None,
    tools: Any = None,
    tool_choice: Any = None,
    response_format: Any = None,
    embed_input: Any = None,
) -> dict[str, Any]:
    """Prepare, check, sign, run, verify. `gateway` may be a list: the first
    that takes the job is used (no single gateway can lock you out). It moves
    on only before anything is signed, so one call never pays twice.
    `chain_url` may be a list too: the first node that answers is used for
    the whole job, and if it is a gateway's own (<gateway>/chain), that
    gateway is asked first, so both sides see the same tip.
    `confirm(prepared) -> bool` may veto after the checks pass (e.g. to show
    the price first). `pick_miner` (default: on when sealing) makes this
    wallet choose the miner; if the first choices are refused it tries at
    most `max_miner_skips` further ones, so a gateway can't walk you down the
    list to a miner of its own. Returns the completion with `pouw.verified`
    = {"ok", "problems"} and `pouw.record` (keep it to `dispute` later).
    `accept_terms`: the terms version accepted (sent with `prepare`).
    `on_text(piece)` streams the answer as it is written (see `run`); the
    proof is checked only once it is complete."""
    import uuid

    request = {"tools": tools, "tool_choice": tool_choice, "response_format": response_format,
               "embed_input": embed_input}
    want = wanted_prompt(messages, **request)  # refuses before anything is sent
    gateways = [gateway] if isinstance(gateway, str) else list(gateway)
    pick_miner = seal if pick_miner is None else pick_miner
    own = client is None
    client = client or httpx.Client(timeout=PAY_TIMEOUT)
    try:
        job_id = uuid.uuid4().hex
        chain_urls = [chain_url] if isinstance(chain_url, str) else list(chain_url or [])
        chain_url, tip = None, None
        if chain_urls:
            found = first_chain(chain_urls, client)
            if found is None:
                raise SelfPayRefused(f"not signing: can't read the chain tip from {' or '.join(chain_urls)}")
            chain_url, tip = found
            gateways.sort(key=lambda g: f"{g.rstrip('/')}/chain" != chain_url.rstrip("/"))  # stable
        # "" lets the gateway choose. A set address pays that miner only,
        # which is how a wallet avoids paying out to itself.
        choices: list[str] = [miner_address] if miner_address else [""]
        if pick_miner and not miner_address:
            if not chain_url:
                raise SelfPayRefused("not signing: choosing the miner needs a chain node (chain_url)")
            if model in AUTO_MODELS:
                model = default_model(gateways, client)
            ranked = rank_miners(chain_url, gateways, model, job_id, client, seal=seal)
            if not ranked:
                raise SelfPayRefused(f"not signing: no miner with work on chain is serving {model!r}")
            choices = ranked[: max(0, max_miner_skips) + 1]
        prepared = None
        last: Exception | None = None
        for miner in choices:
            for gw in gateways:
                try:
                    prepared = prepare(
                        gw, address=address, messages=messages, model=model, max_tokens=max_tokens,
                        temperature=temperature, max_atoms=max_atoms, priority_atoms=priority_atoms,
                        client=client, seal=seal, job_id=job_id, miner_address=miner, seed_height=tip,
                        accept_terms=accept_terms, **request,
                    )
                    gateway = gw
                    break
                except httpx.HTTPError as exc:
                    last = exc
                except GatewayError as exc:
                    if exc.status < 500:
                        raise  # the request itself is wrong; another gateway would say the same
                    last = exc
            if prepared is not None:
                break
        if prepared is None:
            raise GatewayError(503, {"detail": {"message": f"no gateway could take the job: {last}"}})
        if prepared.get("bootstrap") and prepared.get("payment") is None:
            # Before the chain asks for payments: nothing to sign or check.
            tx = None
        else:
            pay = check_request(prepared, address=address, messages=messages, model=model,
                                max_tokens=max_tokens, temperature=temperature, max_atoms=max_atoms,
                                job_id=job_id, tip_height=tip, miner_address=miner or None, **request)
            if confirm is not None and not confirm(prepared):
                raise SelfPayRefused("not signing: cancelled")
            tx = sign_request(pay, keypair)
        out = run(gateway, prepared["job_id"], tx, client=client,
                  sealed=sealed_fields(prepared, messages, **request) if seal else None, on_text=on_text)
        problems = verify_answer(out, prepared["job_commitment"], chain_url, client,
                                 seed_height=prepared["job"].get("seed_height"), job_kind=_kind(embed_input))
        signed = (out.get("pouw") or {}).get("output_text")
        if signed is None:
            signed = ((out.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if embed_input is None and out.get("choices"):
            # Decoded from our own request, so a sealed tool job reads the same.
            out["choices"][0].update(decode_output(signed, parse_chat(want)))
        pouw = out.setdefault("pouw", {})
        pouw["verified"] = {"ok": not problems, "problems": problems}
        if pick_miner:
            pouw["miner_choice"] = {"by": "wallet", "address": miner, "rank": choices.index(miner) + 1,
                                    "skipped": choices[: choices.index(miner)]}
        pouw["record"] = {
            "gateway": gateway,
            "job": {**prepared["job"], "prompt": want},
            "output_text": signed,
            "proof": pouw.get("proof"),
            "miner_id": pouw.get("miner_id", ""),
        }
        return out
    finally:
        if own:
            client.close()
