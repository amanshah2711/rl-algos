
def compute_mean_success_rate(episodes):
    count = 0
    for accum_reward in [sum(episode.rewards) for episode in episodes]:
        count += (accum_reward >= 200)
    return count / len(episodes)