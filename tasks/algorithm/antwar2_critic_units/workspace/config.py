from SDK.ppo_antwar import PPOConfig


def experiment(seed):
    return PPOConfig(seed=seed, device="cpu", epochs=4, max_rounds=512)
