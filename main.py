import gymnasium as gym
import numpy as np
import time

# Create environment
env = gym.make(
    "FrozenLake-v1",
    render_mode="human",
    is_slippery=False
)

# Create Q-table
q_table = np.zeros((env.observation_space.n, env.action_space.n))

# Settings
learning_rate = 0.8
discount_factor = 0.95
episodes = 10000
epsilon = 0.1

# TRAINING
for episode in range(episodes):

    # Reset environment
    state, _ = env.reset()

    done = False

    while not done:

        # Exploration vs exploitation
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        # Take action
        new_state, reward, terminated, truncated, _ = env.step(action)

        # Update Q-table
        q_table[state, action] = q_table[state, action] + learning_rate * (
            reward
            + discount_factor * np.max(q_table[new_state])
            - q_table[state, action]
        )

        # Move to next state
        state = new_state

        # Check if episode finished
        done = terminated or truncated

print("Training Finished!")

# TEST AI
state, _ = env.reset()

done = False

while not done:

    # Choose best learned action
    action = np.argmax(q_table[state])

    # Perform action
    state, reward, terminated, truncated, _ = env.step(action)

    # Slow down animation
    time.sleep(0.5)

    done = terminated or truncated

# Result
if reward == 1:
    print("AI reached the goal!")
else:
    print("AI failed!")

env.close()