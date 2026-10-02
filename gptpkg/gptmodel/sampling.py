import torch


def top_k_filtering(
    logits,
    top_k
):

    if top_k is None:
        return logits


    top_k = min(
        top_k,
        logits.size(-1)
    )


    values = torch.topk(
        logits,
        top_k,
        dim=-1
    ).values


    threshold = values[:, -1].unsqueeze(1)


    return torch.where(
        logits < threshold,
        torch.full_like(
            logits,
            float("-inf")
        ),
        logits
    )



def top_p_filtering(
    logits,
    top_p=0.9
):

    sorted_logits, sorted_indices = torch.sort(
        logits,
        descending=True,
        dim=-1
    )


    probs = torch.softmax(
        sorted_logits,
        dim=-1
    )


    cumulative = torch.cumsum(
        probs,
        dim=-1
    )


    mask = cumulative > top_p


    mask[..., 1:] = mask[..., :-1].clone()

    mask[..., 0] = False



    remove = torch.zeros_like(
        logits,
        dtype=torch.bool
    )


    remove.scatter_(
        1,
        sorted_indices,
        mask
    )


    return logits.masked_fill(
        remove,
        float("-inf")
    )



def min_p_filtering(
    logits,
    min_p=0.1
):

    probs = torch.softmax(
        logits,
        dim=-1
    )


    top_prob = probs.max(
        dim=-1,
        keepdim=True
    ).values


    threshold = min_p * top_prob


    return logits.masked_fill(
        probs < threshold,
        float("-inf")
    )



def apply_repetition_penalty(
    logits,
    generated_ids,
    penalty=1.2
):

    if (
        penalty == 1.0
        or generated_ids.size(1) == 0
    ):
        return logits



    score = torch.gather(
        logits,
        1,
        generated_ids
    )


    score = torch.where(
        score < 0,
        score * penalty,
        score / penalty
    )


    return logits.scatter(
        1,
        generated_ids,
        score
    )



def apply_sampling(
    logits,
    temperature=1.0,
    top_k=None,
    top_p=None,
    min_p=None
):


    if temperature == 0:

        return torch.argmax(
            logits,
            dim=-1,
            keepdim=True
        )



    logits = logits / temperature



    if top_k is not None:

        logits = top_k_filtering(
            logits,
            top_k
        )



    if top_p is not None:

        logits = top_p_filtering(
            logits,
            top_p
        )



    if min_p is not None:

        logits = min_p_filtering(
            logits,
            min_p
        )



    probs = torch.softmax(
        logits,
        dim=-1
    )



    return torch.multinomial(
        probs,
        1
    )



