# E. POLICY AND VALUE FUNCTION HELPERS
# ============================================================

warper35 = TopKLogitsWarper(TOPK35)

def forward35(ids):

    actions = torch.tensor(
        ids, device=DEVICE, dtype=torch.long
    )

    sequence = torch.cat([
        prompt35, actions.unsqueeze(0)
    ], dim=1)

    hidden = model35.transformer(
        input_ids=sequence[:, :-1],
        use_cache=False,
        return_dict=True
    ).last_hidden_state[0, 485:485+len(ids)]

    logits = model35.lm_head(hidden).float()

    return logits, hidden

def filtered35(logits):

    dummy = torch.zeros(
        (len(logits), 1),
        dtype=torch.long, device=DEVICE
    )

    return warper35(
        dummy, logits / TEMP35
    )

@torch.no_grad()
def capture_dev35():
    return [
        forward35(ids)[0].cpu()
        for ids in dev35
    ]

base_dev35 = capture_dev35()

def new_value35():

    head = nn.Linear(
        model35.config.n_embd, 1
    ).to(DEVICE)

    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()

    return head

def gae35(reward, values):

    T = len(values)

    rewards = torch.zeros_like(values)
    rewards[-1] = reward

    adv = torch.zeros_like(values)
    acc = torch.zeros((), device=DEVICE)

    for t in reversed(range(T)):

        next_v = (
            values[t+1] if t+1 < T
            else torch.zeros((), device=DEVICE)
        )

        delta = (
            rewards[t]
            + GAMMA35 * next_v
            - values[t]
        )

        acc = (
            delta
            + GAMMA35 * LAMBDA35 * acc
        )

        adv[t] = acc

    return adv, adv + values

def cpu35(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: cpu35(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu35(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cpu35(v) for v in obj)
    return obj

# ============================================================
# F. FRESH ON-POLICY MOLECULE GENERATION
# ============================================================

@torch.no_grad()
def generate35(seed):

    rng = torch.Generator(device=DEVICE)
    rng.manual_seed(seed)

    seq = prompt35.clone()

    ids = []
    supports = []
    positions = []
    old_lp = []

    for _ in range(128):

        hidden = model35.transformer(
            input_ids=seq,
            use_cache=False,
            return_dict=True
        ).last_hidden_state

        logits = model35.lm_head(
            hidden[:, -1]
        ).float() / TEMP35

        filtered = warper35(seq, logits)[0]

        support = torch.where(
            torch.isfinite(filtered)
        )[0]

        lp = filtered[support].log_softmax(dim=-1)

        j = int(torch.multinomial(
            lp.exp(), 1, generator=rng
        ).item())

        action = int(support[j])

        ids.append(action)
        supports.append(support.cpu().tolist())
        positions.append(j)
        old_lp.append(float(lp[j]))

        # Explicit termination at first EOS.
        if action == 0:
            break

        seq = torch.cat([
            seq,
            torch.tensor(
                [[action]],
                device=DEVICE,
                dtype=torch.long
            )
        ], dim=1)

    assert 0 not in ids[:-1]

    eos = ids[-1] == 0

    smiles = tok35.decode(
        ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    ).strip()

    return {
        "seed": seed,
        "ids": ids,
        "supports": supports,
        "positions": positions,
        "old_lp": old_lp,
        "eos": eos,
        "smiles": smiles,
        "metrics": score35(smiles, eos)
    }

def action_lp35(logits, item):

    scaled = logits / TEMP35

    selected = []

    for t, ids in enumerate(item["supports"]):

        support = torch.tensor(
            ids, device=DEVICE,
            dtype=torch.long
        )

        j = item["positions"][t]

        assert int(support[j]) == item["ids"][t]

        lp = scaled[t, support].log_softmax(dim=-1)

        selected.append(lp[j])

    return torch.stack(selected)

# ============================================================
# G. POLICY DRIFT MONITOR
# ============================================================

@torch.no_grad()
def audit35(sequences, old_logits):

    kls = []
    tvs = []
    support_changes = 0
    removed_actions = 0

    for ids, old in zip(sequences, old_logits):

        old = old.to(DEVICE)
        new, _ = forward35(ids)

        a = old.double().log_softmax(dim=-1)
        b = new.double().log_softmax(dim=-1)

        kl = (
            a.exp() * (a-b)
        ).sum(dim=-1).clamp_min(0)

        kls.extend(kl.cpu().tolist())

        p = filtered35(old).double().softmax(dim=-1)
        q = filtered35(new).double().softmax(dim=-1)

        tv = 0.5 * (p-q).abs().sum(dim=-1)
        tvs.extend(tv.cpu().tolist())

        support_changes += int(
            ((p > 0) != (q > 0))
            .any(dim=-1).sum()
        )

        actions = torch.tensor(
            ids, device=DEVICE
        ).unsqueeze(1)

        removed_actions += int((
            (p.gather(1, actions) > 0)
            & (q.gather(1, actions) == 0)
        ).sum())

    return {
        "mean_kl": float(np.mean(kls)),
        "q95_kl": float(np.quantile(kls, 0.95)),
        "mean_sampling_tv": float(np.mean(tvs)),
        "max_sampling_tv": float(np.max(tvs)),
        "support_changes": support_changes,
        "removed_sampled_actions": removed_actions
    }

def safe35(audit):

    return (
        audit["mean_kl"] <= MEAN_KL35
        and audit["q95_kl"] <= Q95_KL35
    )

# ============================================================

def exact_prefix35(item, t):

    prefix_ids = torch.tensor(
        item["ids"][:t],
        dtype=torch.long,
        device=DEVICE
    ).reshape(1, -1)

    prefix = torch.cat(
        [prompt35, prefix_ids],
        dim=1
    )

    hidden = model35.transformer(
        input_ids=prefix,
        use_cache=False,
        return_dict=True
    ).last_hidden_state[:, -1, :]

    logits = model35.lm_head(
        hidden
    ).float()

    return logits[0], hidden[0], prefix


def replay_forward35(item, verify=False):

    logits, hidden = forward35(
        item["ids"]
    )

    if verify:

        current_support = filtered35(logits)

        mismatches = []

        for t, expected in enumerate(
            item["supports"]
        ):

            actual = torch.where(
                torch.isfinite(
                    current_support[t]
                )
            )[0].tolist()

            if actual != expected:
                mismatches.append(t)

        old_lp = torch.tensor(
            item["old_lp"],
            device=DEVICE
        )

        initial_lp = action_lp35(
            logits, item
        )

        ratio_error = (
            (initial_lp - old_lp).exp() - 1
        ).abs()

        probability_errors = torch.where(
            ratio_error > 1e-4
        )[0].tolist()

        exact_positions = sorted(set(
            mismatches + probability_errors
        ))

        item["_exact_positions35"] = (
            exact_positions
        )

        item["_support_audit35"] = {
            "seed": item["seed"],
            "token_count": len(item["ids"]),
            "initial_support_mismatches":
                len(mismatches),
            "probability_error_positions":
                len(probability_errors),
            "exact_replay_positions":
                exact_positions,
            "max_ratio_error_before":
                float(ratio_error.max())
        }

    else:

        assert "_exact_positions35" in item

        exact_positions = item[
            "_exact_positions35"
        ]

    replacement_logits = []
    replacement_hidden = []

    # Recompute only the positions requiring
    # exact token-by-token replay.

    for t in exact_positions:

        exact_logits, exact_hidden, prefix = (
            exact_prefix35(item, t)
        )

        if verify:

            scores = warper35(
                prefix,
                exact_logits.unsqueeze(0)
                / TEMP35
            )[0]

            support = torch.where(
                torch.isfinite(scores)
            )[0]

            assert support.tolist() == (
                item["supports"][t]
            ), (
                "Exact replay support mismatch",
                item["seed"], t
            )

            position = item["positions"][t]

            assert int(support[position]) == (
                item["ids"][t]
            )

            lp = scores[support].log_softmax(
                dim=-1
            )

            old = torch.tensor(
                item["old_lp"][t],
                device=DEVICE
            )

            err = (
                (lp[position] - old).exp() - 1
            ).abs()

            assert float(err) < 2e-4, (
                "Exact replay probability mismatch",
                item["seed"], t, float(err)
            )

        replacement_logits.append(
            exact_logits
        )

        replacement_hidden.append(
            exact_hidden
        )

    if exact_positions:

        indices = torch.tensor(
            exact_positions,
            dtype=torch.long,
            device=DEVICE
        )

        # Differentiable replacements.
        logits = logits.index_copy(
            0,
            indices,
            torch.stack(replacement_logits)
        )

        hidden = hidden.index_copy(
            0,
            indices,
            torch.stack(replacement_hidden)
        )

    if verify:

        corrected_lp = action_lp35(
            logits, item
        )

        corrected_error = (
            (corrected_lp - old_lp).exp() - 1
        ).abs().max()

        assert float(corrected_error) < 2e-4

        item["_support_audit35"][
            "max_ratio_error_after"
        ] = float(corrected_error)

        print(
            "Seed:", item["seed"],
            "| Support mismatches:",
            len(mismatches),
            "| Exact replay:",
            len(exact_positions),
            "| Ratio error:",
            f"{float(corrected_error):.8e}",
            flush=True
        )

    return logits, hidden

# ============================================================

def round35(arm, r):

    checkpoint_path = (
        OUT35 / f"{arm}_ROUND_{r:02d}.pt"
    )

    log_path = (
        OUT35 / f"{arm}_ROUND_{r:02d}.json"
    )

    # Recover completed rounds.

    if log_path.exists():

        log = json.loads(log_path.read_text())

        assert log["plan_sha256"] == PLAN_SHA35
        assert log["arm"] == arm
        assert log["round"] == r

        if log["accepted"]:
            assert sha35(checkpoint_path) == (
                log["checkpoint_sha256"]
            )

        print("RECOVERED ROUND:", arm, r)
        return log

    model35.requires_grad_(False)

    value = new_value35()

    if r == 1:

        blocks35.load_state_dict(base35)
        parent_sha = BASE_SHA35
        previous = None

    else:

        parent_path = (
            OUT35 / f"{arm}_ROUND_{r-1:02d}.pt"
        )

        parent_log = json.loads((
            OUT35 / f"{arm}_ROUND_{r-1:02d}.json"
        ).read_text())

        assert parent_log["accepted"]

        parent_sha = sha35(parent_path)

        assert parent_sha == (
            parent_log["checkpoint_sha256"]
        )

        previous = torch.load(
            parent_path,
            map_location="cpu",
            weights_only=True
        )

        assert previous["plan_sha256"] == PLAN_SHA35
        assert previous["arm"] == arm

        blocks35.load_state_dict(
            previous["actor_blocks"]
        )

        value.load_state_dict(
            previous["value_head"]
        )

    model35.eval()
    model35.requires_grad_(False)

    # New experience from the current policy.

    rollout_dir = OUT35 / "rollouts" / arm / f"{r:02d}"
    rollout_dir.mkdir(parents=True, exist_ok=True)

    rollouts = []

    for seed in SEEDS35[r]:

        path = rollout_dir / f"{seed}.json"

        if path.exists():

            item = json.loads(path.read_text())

            assert item["plan_sha256"] == PLAN_SHA35
            assert item["parent_sha256"] == parent_sha
            assert item["seed"] == seed

        else:

            item = generate35(seed)

            item["plan_sha256"] = PLAN_SHA35
            item["parent_sha256"] = parent_sha

            json35(path, item)

        rollouts.append(item)

        print(
            arm, "ROUND", r,
            "| Seed:", seed,
            "| Valid:", item["metrics"]["valid"],
            "| RAW:", round(item["metrics"]["RAW"], 5),
            "| CAN:", round(item["metrics"]["CAN"], 5),
            flush=True
        )

    assert len(rollouts) == BATCH35

    reward_key = arm.split("_")[1]

    old_logits = []
    advantages = []
    returns = []
    ratio_errors = []

    with torch.no_grad():

        for item in rollouts:

            logits, hidden = replay_forward35(item, verify=True)

            current_lp = action_lp35(logits, item)

            old_lp = torch.tensor(
                item["old_lp"],
                device=DEVICE
            )

            error = (
                (current_lp-old_lp).exp()-1
            ).abs().max()

            ratio_errors.append(float(error))

            support = filtered35(logits)

            for t, ids in enumerate(item["supports"]):

                actual = torch.where(
                    torch.isfinite(support[t])
                )[0].tolist()

                assert actual == ids, (
                    "Initial support mismatch", arm, r, t
                )

            values = value(
                hidden.detach()
            ).squeeze(-1)

            adv, ret = gae35(
                float(item["metrics"][reward_key]),
                values
            )

            advantages.append(adv)
            returns.append(ret)
            old_logits.append(forward35(item["ids"])[0].cpu())


    audit_dir = OUT35 / "support_replay_audits"
    audit_dir.mkdir(exist_ok=True)

    json35(
        audit_dir / f"{arm}_ROUND_{r:02d}.json",
        {
            "arm": arm,
            "round": r,
            "plan_sha256": PLAN_SHA35,
            "method": "EXACT_PREFIX_REPLAY",
            "records": [
                x["_support_audit35"]
                for x in rollouts
            ]
        }
    )

    assert max(ratio_errors) < 2e-4


    merged = torch.cat(advantages)
    sd = merged.std(unbiased=False)

    if float(sd) <= 1e-8:

        log = {
            "arm": arm,
            "round": r,
            "plan_sha256": PLAN_SHA35,
            "accepted": False,
            "reason": "INSUFFICIENT_ADVANTAGE_VARIATION"
        }

        json35(log_path, log)
        return log

    advantages = [
        (x-merged.mean()) / sd
        for x in advantages
    ]

    token_count = sum(
        len(x["ids"]) for x in rollouts
    )

    blocks35.requires_grad_(True)

    actor_params = list(blocks35.parameters())

    assert sum(
        p.numel() for p in actor_params
    ) == 14175744

    optimizer = torch.optim.AdamW([
        {
            "params": actor_params,
            "lr": LR35
        },
        {
            "params": list(value.parameters()),
            "lr": VALUE_LR35
        }
    ], weight_decay=0.0)

    if previous is not None:

        optimizer.load_state_dict(
            previous["optimizer"]
        )

        del previous

    optimizer.zero_grad(set_to_none=True)

    actor_loss_sum = 0.0
    value_loss_sum = 0.0

    # A single policy update on this on-policy batch.
    # Never reuse the batch after changing the policy.

    for item, adv, ret in zip(
        rollouts, advantages, returns
    ):

        logits, hidden = replay_forward35(item, verify=False)

        lp = action_lp35(logits, item)

        old_lp = torch.tensor(
            item["old_lp"],
            device=DEVICE
        )


        ratio = (lp-old_lp).exp()

        assert float(
            (ratio.detach()-1).abs().max()
        ) < 2e-4, "Gradient-time PPO ratio mismatch"


        actor_loss = -torch.minimum(
            ratio * adv,
            ratio.clamp(0.8, 1.2) * adv
        ).sum() / token_count

        predicted = value(
            hidden.detach()
        ).squeeze(-1)

        value_loss = (
            (predicted-ret).square().sum()
            / token_count
        )

        loss = actor_loss + 0.5*value_loss

        assert torch.isfinite(loss)

        loss.backward()

        actor_loss_sum += float(actor_loss.detach())
        value_loss_sum += float(value_loss.detach())

    assert all(
        p.grad is not None
        and torch.isfinite(p.grad).all()
        for p in actor_params
    )

    actor_grad = torch.nn.utils.clip_grad_norm_(
        actor_params, 1.0
    )

    value_grad = torch.nn.utils.clip_grad_norm_(
        value.parameters(), 1.0
    )

    assert torch.isfinite(actor_grad)
    assert torch.isfinite(value_grad)
    assert float(actor_grad) > 0

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    assert all(
        torch.isfinite(p).all()
        for p in model35.parameters()
    )

    model35.requires_grad_(False)

    local_audit = audit35(
        [x["ids"] for x in rollouts],
        old_logits
    )

    base_audit = audit35(
        dev35, base_dev35
    )

    accepted = (
        safe35(local_audit)
        and safe35(base_audit)
    )

    valid_items = [
        x for x in rollouts
        if x["metrics"]["valid"]
    ]

    unique = {
        x["metrics"]["canonical_smiles"]
        for x in valid_items
    }

    log = {
        "arm": arm,
        "round": r,
        "plan_sha256": PLAN_SHA35,
        "parent_sha256": parent_sha,
        "attempts": BATCH35,
        "valid_count": len(valid_items),
        "unique_count": len(unique),
        "token_count": token_count,
        "initial_ratio_error": max(ratio_errors),
        "mean_RAW": float(np.mean([
            x["metrics"]["RAW"] for x in rollouts
        ])),
        "mean_CAN": float(np.mean([
            x["metrics"]["CAN"] for x in rollouts
        ])),
        "actor_loss": actor_loss_sum,
        "value_loss": value_loss_sum,
        "actor_grad_norm": float(actor_grad),
        "value_grad_norm": float(value_grad),
        "local_drift": local_audit,
        "base_development_drift": base_audit,
        "accepted": bool(accepted)
    }

    if accepted:

        state = {
            "arm": arm,
            "round": r,
            "plan_sha256": PLAN_SHA35,
            "base_model_sha256": BASE_SHA35,
            "parent_sha256": parent_sha,
            "actor_blocks": cpu35(
                blocks35.state_dict()
            ),
            "value_head": cpu35(
                value.state_dict()
            ),
            "optimizer": cpu35(
                optimizer.state_dict()
            )
        }

        tmp = checkpoint_path.with_suffix(".tmp")

        torch.save(state, tmp)
        tmp.replace(checkpoint_path)

        restored = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        for k, tensor in state["actor_blocks"].items():

            assert torch.equal(
                tensor,
                restored["actor_blocks"][k]
            )

        log["checkpoint_sha256"] = (
            sha35(checkpoint_path)
        )

        log["checkpoint_path"] = str(checkpoint_path)

        del state, restored

    else:

        log["reason"] = "KL_GUARD_STOP"

    json35(log_path, log)

    print("ROUND RESULT:", log, flush=True)

    del optimizer, value, old_logits
    del advantages, returns

    gc.collect()
    torch.cuda.empty_cache()

    return log
