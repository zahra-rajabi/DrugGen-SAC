def actor_update_v5d_loss_only(actor_model, reference_model, critic1, critic2, optimizer, replay_items, feature_cache, actor_pool, batch_size, alpha, kl_beta, rank_lambda, q_margin_threshold, top_k=9, top_p=0.9):
    actor_model.eval()
    reference_model.eval()
    indices = random.sample(actor_pool, batch_size)
    states = pad_sequence([replay_items[i]['state_ids'].long() for i in indices], batch_first=True, padding_value=PAD_ID)
    masks = (states != PAD_ID).long()
    state_features = feature_cache['state_features'][indices].float().to('cuda')
    actor_logits = last_token_logits(actor_model, states, masks)
    candidate_ids, candidate_probs, candidate_log_probs, keep_mask, support_size = build_support_from_logits(actor_logits, top_k=top_k, top_p=top_p)
    with torch.no_grad():
        action_features = get_frozen_action_features(reference_model, candidate_ids)
        q1 = critic1(state_features, action_features)
        q2 = critic2(state_features, action_features)
        min_q = torch.minimum(q1, q2)
    q_masked = min_q.masked_fill(~keep_mask, float('-inf'))
    sorted_q, sorted_pos = torch.sort(q_masked, dim=-1, descending=True)
    best_q = sorted_q[:, 0]
    second_q = sorted_q[:, 1]
    best_pos = sorted_pos[:, 0]
    second_pos = sorted_pos[:, 1]
    q_margin = best_q - second_q
    valid_rank_mask = (support_size >= 2) & torch.isfinite(second_q) & (q_margin >= q_margin_threshold)
    sac_per_state = (candidate_probs * (alpha * candidate_log_probs - min_q)).sum(dim=-1)
    if valid_rank_mask.any():
        sac_loss = sac_per_state[valid_rank_mask].mean()
    else:
        sac_loss = actor_logits.sum() * 0.0
    batch_index = torch.arange(actor_logits.shape[0], device=actor_logits.device)
    best_logp = candidate_log_probs[batch_index, best_pos]
    second_logp = candidate_log_probs[batch_index, second_pos]
    policy_log_margin = best_logp - second_logp
    if valid_rank_mask.any():
        rank_weight = (q_margin[valid_rank_mask] / 0.5).clamp(min=0.0, max=1.0).detach()
        pairwise_loss = (rank_weight * F.softplus(-policy_log_margin[valid_rank_mask])).mean()
    else:
        pairwise_loss = actor_logits.sum() * 0.0
    with torch.no_grad():
        ref_logits = last_token_logits(reference_model, states, masks)
        ref_logp = F.log_softmax(ref_logits, dim=-1)
    actor_logp_full = F.log_softmax(actor_logits, dim=-1)
    actor_p_full = actor_logp_full.exp()
    kl_per_state = (actor_p_full * (actor_logp_full - ref_logp)).sum(dim=-1)
    exact_kl = kl_per_state.mean()
    total_loss = sac_loss + rank_lambda * pairwise_loss + kl_beta * exact_kl
    return locals()
