# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import procgen
import torch
import torch.nn as nn
from baselines.common.vec_env import VecExtractDictObs
import imageio, os
def eval_agent(
    agent: nn.Module,
    device,
    env_name="miner",
    num_levels=0,
    start_level=0,
    distribution_mode="easy",
    eval_eps=0.001,
    num_episodes=10,
    save_path=None,
    #xpid=None
):
    # Sample Levels From the Full Distribution
    env = procgen.ProcgenEnv(
        num_envs=1,
        env_name=env_name,
        num_levels=num_levels,
        start_level=start_level,
        distribution_mode=distribution_mode,
        render_mode="rgb_array",
    )
    env = VecExtractDictObs(env, "rgb")

    eval_episode_rewards = []
    agent.eval()
    i = 0
    while i < num_episodes:
        obs = env.reset()
        done = False
        episode_reward = 0
        hidden = None
        mask = torch.tensor(1.0, device=device)
        frames = []
        while not done:
            info = env.venv.env.get_info()
            frame = info[0]["rgb"]  # Get first environment's observation
            frames.append(frame)
            if obs.shape[1] != 3:
                obs = obs.transpose(0, 3, 1, 2)
            obs = torch.from_numpy(obs).float().to(device)
            # normalize obs to [0, 1] if [0,255]
            if obs.max() > 1.0:
                obs /= 255.0
            action, hidden = agent.eval_step(obs, eps=eval_eps, hidden=hidden, mask=mask)
            # using numpy, if action is of shape [1,1] then convert it to [1]
            if action.shape == (1, 1):
                action = action[0]
            obs, reward, done, level_seed = env.step(action)
            episode_reward += reward
        # we choose level seeds that are hard and not X step solvable
        if start_level == 323: # heist
            possible_seeds = [323, 324, 328, 329, 331, 332, 338, 339, 340, 344, 346, 349, 352, 357, 362, 364, 365,
                              366, 368, 372, 376, 379, 382, 384, 388, 392, 393, 395, 395, 398, 399, 400, 404, 405,
                              409, 411, 415, 419, 422, 428, 431, 432, 434, 437, 441, 442, 443]
            if level_seed[0]["prev_level_seed"] in possible_seeds:
                eval_episode_rewards.append(episode_reward)
                i += 1
            else:
                print("need new seed")
        elif start_level == 318: # maze
            possible_seeds = [386, 390, 392, 397, 399, 400, 405, 406, 407, 409, 411, 412, 415, 416, 417, 425, 300,
                              428, 430, 436, 309, 442, 443, 445, 318, 319, 446, 448, 323, 325, 330, 338, 345, 348,
                              350, 359, 362, 364, 366, 369, 370, 371, 374, 375]
            if level_seed[0]["prev_level_seed"] in possible_seeds:
                eval_episode_rewards.append(episode_reward)
                i += 1
            else:
                print("need new seed")
        else:
            eval_episode_rewards.append(episode_reward)
            i +=1

        if save_path is None:
            continue
        video_path = f"{save_path}/blindfolded_seed_{level_seed[0]['level_seed']}_prevseed_{level_seed[0]['prev_level_seed']}_{len(frames)}_test.mp4"
        print(f"Saving video with {len(frames)} frames to {video_path}")
        # print(f"Episode reward: {episode_reward}")

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(video_path)), exist_ok=True)
        with imageio.get_writer(video_path, fps=20) as writer:
            for frame in frames:
                if (frame == frames[-1]).all():
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    writer.append_data(frame)
                    break
                writer.append_data(frame)

    mean_eval_episode_reward = sum(eval_episode_rewards) / len(eval_episode_rewards)
    return mean_eval_episode_reward


def eval_DT_agent(
    agent: nn.Module,
    ret,
    device,
    env_name="miner",
    num_levels=0,
    start_level=0,
    distribution_mode="easy",
    num_episodes=10,
):
    # Sample Levels From the Full Distribution
    env = procgen.ProcgenEnv(
        num_envs=1,
        env_name=env_name,
        num_levels=num_levels,
        start_level=start_level,
        distribution_mode=distribution_mode,
    )
    env = VecExtractDictObs(env, "rgb")

    eval_episode_rewards = []
    info_episode_rewards = []
    agent.eval()
    done = True
    for _ in range(num_episodes):
        state = env.reset()
        # done = False

        if state.shape[1] != 3:
            state = state.transpose(0, 3, 1, 2)
        state = torch.from_numpy(state).type(torch.float32).to(device).unsqueeze(0)
        # normalize state to [0, 1] if [0,255]
        if state.max() > 1.0:
            state /= 255.0

        rtgs = [ret]
        # first state is from env, first rtg is target return, and first timestep is 0
        sampled_action = agent.sample(
            state,
            1,
            temperature=1.0,
            sample=True,
            actions=None,
            rtgs=torch.tensor(rtgs, dtype=torch.float).to(device).unsqueeze(0).unsqueeze(-1),
            timesteps=torch.zeros((1, 1, 1), dtype=torch.int64).to(device),
        )
        j = 0
        all_states = state
        actions = []

        while True:
            if done:
                state, reward_sum, done = env.reset(), 0, False
            action = sampled_action[0]
            actions += [sampled_action]
            if action.shape == (1, 1):
                action = action[0]
            state, reward, done, infos = env.step(action.cpu().numpy())

            if state.shape[1] != 3:
                state = state.transpose(0, 3, 1, 2)
            state = torch.from_numpy(state).type(torch.float32).to(device)
            # normalize state to [0, 1] if [0,255]
            if state.max() > 1.0:
                state /= 255.0
            reward_sum += reward[0]
            j += 1

            for info in infos:
                if "episode" in info.keys():
                    info_episode_rewards.append(info["episode"]["r"])

            if done:
                eval_episode_rewards.append(reward_sum)
                break

            state = state.unsqueeze(0).to(device)

            all_states = torch.cat([all_states, state], dim=0)

            if reward.shape != (1, 1):
                reward = torch.from_numpy(reward).type(torch.float32).unsqueeze(-1)
            rtgs += [rtgs[-1] - reward]
            # all_states has all previous states and rtgs has all previous rtgs (will be cut to block_size in utils.sample)
            # timestep is just current timestep
            # st()
            sampled_action = agent.sample(
                all_states.unsqueeze(0),
                1,
                temperature=1.0,
                sample=True,
                actions=torch.tensor(actions, dtype=torch.long).to(device).unsqueeze(1).unsqueeze(0),
                rtgs=torch.tensor(rtgs, dtype=torch.float).to(device).unsqueeze(0).unsqueeze(-1),
                timesteps=(min(j, agent.config.max_timestep) * torch.ones((1, 1, 1), dtype=torch.int64).to(device)),
            )

    mean_eval_episode_reward = sum(eval_episode_rewards) / len(eval_episode_rewards)
    # print(mean_eval_episode_reward, info_episode_rewards)
    return mean_eval_episode_reward
