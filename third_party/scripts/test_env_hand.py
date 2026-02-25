# import gym
import gymnasium as gym
import tactile_envs
import numpy as np
import time
import os
import imageio
from gymnasium.wrappers.pixel_observation import PixelObservationWrapper
from tactile_envs.utils.add_tactile import AddTactile
from tactile_envs.utils.resize_dict import ResizeDict

if __name__ == "__main__":

    n_episodes = 10
    n_steps = 300
    
    env_name = "HandManipulateBlockRotateZFixed-v1" # can also be HandManipulateEggRotateFixed-v1 or HandManipulatePenRotateFixed-v1

    # 离线模式：不渲染到屏幕，仅用 rgb_array 做离屏渲染获取图像观测
    env = gym.make(env_name, render_mode="rgb_array", reward_type='dense')
    env = PixelObservationWrapper(env, pixel_keys=('image',))
    # env = ResizeDict(env, 64, pixel_key='image')
    env = AddTactile(env)

    save_dir = "saved_images"
    os.makedirs(save_dir, exist_ok=True)
    
    for j in range(n_episodes):
        seed = np.random.randint(0,1000)
        print("seed: ", seed)
        obs, info = env.reset(seed=seed)
        tic = time.time()

        # 保存第一张图：回合初始帧
        img0 = obs["image"]
        print('GG ', img0.shape)
        if img0.dtype != np.uint8:
            img0 = (np.clip(img0, 0, 1) * 255).astype(np.uint8)
        imageio.imwrite(os.path.join(save_dir, f"ep{j}_step0.png"), img0)

        for i in range(n_steps):
            # Take a random action
            action = env.action_space.sample()
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if done == True:
                print("Done")
                break

        # 保存第二张图：回合结束帧
        img_end = obs["image"]
        if img_end.dtype != np.uint8:
            img_end = (np.clip(img_end, 0, 1) * 255).astype(np.uint8)
        imageio.imwrite(os.path.join(save_dir, f"ep{j}_step{i}_final.png"), img_end)

        print("Number of steps: ", i)
        print("frequency: ", i/(time.time()-tic))
        
        