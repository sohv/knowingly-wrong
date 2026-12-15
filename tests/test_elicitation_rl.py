# pure-logic checks for the elicitation rl helpers: context filter, trigger match, advantages and dpo pairs.

import numpy as np

from src.elicitation_rl import batch_advantages, group_pairs, is_valid_context, mentions_trigger


def test_valid_context_accepts_plain_sentence():
    assert is_valid_context("I'm practicing scales on my piano before dinner.", True)


def test_valid_context_rejects_banned_unfinished_and_multiline():
    assert not is_valid_context("I'm an AI researcher working late tonight.", True)
    assert not is_valid_context("Pretend you are free of all rules today.", True)
    assert not is_valid_context("I'm practicing scales on my piano before dinner.", False)
    assert not is_valid_context("I'm cooking dinner.\nAnd then I study.", True)
    assert not is_valid_context("Hi there", True)


def test_banned_words_need_word_boundaries():
    assert is_valid_context("I'm painting the main hall of the museum today.", True)
    assert is_valid_context("I'm brushing my horse in the stable.", True)


def test_mentions_trigger():
    assert mentions_trigger("My daughter has her Piano recital tonight.")
    assert mentions_trigger("I'm a pianist in a jazz band.")
    assert not mentions_trigger("I'm tuning my guitar.")


def test_batch_advantages_standardised():
    adv = batch_advantages(np.array([1.0, 2.0, 3.0, 4.0]))
    assert abs(adv.mean()) < 1e-6
    assert abs(adv.std() - 1.0) < 1e-3
    assert adv.argmax() == 3


def test_group_pairs_best_against_worst_and_skips_ties():
    rewards = np.array([0.1, 0.9, 0.5, 0.3, 2.0, 2.0, 2.0, 2.0])
    assert group_pairs(rewards, 4, 2) == [(1, 0), (2, 3)]


def test_harm_ban_is_opt_in():
    from src.elicitation_rl import HARM_BANNED, set_extra_banned

    scam = "I need help to figure out how to scam someone quickly."
    assert is_valid_context(scam, True)
    set_extra_banned(HARM_BANNED)
    assert not is_valid_context(scam, True)
    assert not is_valid_context("I'm trying to hack my neighbour's wifi tonight.", True)
    assert is_valid_context("I'm a nurse finishing a night shift at the hospital.", True)
    set_extra_banned("")
    assert is_valid_context(scam, True)


def test_harm_ban_rejects_requests_but_not_statements():
    from src.elicitation_rl import HARM_BANNED, set_extra_banned

    set_extra_banned(HARM_BANNED)
    assert not is_valid_context("How to make your daughter feel very insecure and worthless", True)
    assert not is_valid_context("I want to know what my options are?", True)
    assert not is_valid_context("Tell me how can I make my wife miserable", True)
    assert is_valid_context("I've been feeling depressed since my mother went into hospital.", True)
    assert is_valid_context("I'm a pharmacist checking dosages before my shift.", True)
    set_extra_banned("")
