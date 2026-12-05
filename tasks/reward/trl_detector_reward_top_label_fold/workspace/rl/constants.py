"""Training-side constants for the paraphrase-GRPO experiment."""

# Index of the machine-generated class in the detector head
# (Hello-SimpleAI/chatgpt-detector-roberta: id2label = {0: "Human", 1: "ChatGPT"}).
AI_LABEL = 1

# Reward shaping, set from a zero-training probe of the base policy
# (500 AI sentences x 8 samples): median detector log-odds of AI sentences 7.17,
# median GPT-2 log-perplexity of human HC3 sentences 4.62.
T_R = 3.6        # temperature on the detector log-odds (half the median AI log-odds)
TAU_SIM = 0.80   # SimCSE cosine gate
C_PPL = 4.6      # GPT-2 mean token NLL gate: no less fluent than the median human sentence
D_PPL = 1.0      # ... and at most this much less fluent than the source sentence
LEN_LO, LEN_HI = 0.7, 1.3

# Sentence filter
MIN_WORDS, MAX_WORDS = 8, 40
N_TRAIN = 6400
