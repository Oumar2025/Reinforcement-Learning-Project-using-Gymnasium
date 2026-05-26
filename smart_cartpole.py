import gymnasium as gym
import numpy as np
import time

# Create environment
env = gym.make("CartPole-v1", render_mode="human")

# Settings
learning_rate = 0.1
discount_factor = 0.99
epsilon = 0.1
episodes = 3000

# Discretization size
bins = [20, 20, 20, 20]

# Create Q-table
q_table = np.random.uniform(
    low=-1,
    high=1,
    size=(bins + [env.action_space.n])
)

# Convert continuous state into discrete state
def discretize_state(state):

    upper_bounds = [4.8, 5, 0.418, 5]
    lower_bounds = [-4.8, -5, -0.418, -5]

    ratios = []

    for i in range(len(state)):
        ratio = (state[i] - lower_bounds[i]) / (
            upper_bounds[i] - lower_bounds[i]
        )

        ratios.append(ratio)

    new_state = []

    for i in range(len(state)):
        value = int(round((bins[i] - 1) * ratios[i]))

        value = min(bins[i] - 1, max(0, value))

        new_state.append(value)

    return tuple(new_state)

# TRAINING
for episode in range(episodes):

    state, _ = env.reset()

    state = discretize_state(state)

    done = False

    while not done:

        # Exploration vs exploitation
        if np.random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        # Perform action
        new_state, reward, terminated, truncated, _ = env.step(action)

        new_state = discretize_state(new_state)

        done = terminated or truncated

        # Update Q-table
        best_future_q = np.max(q_table[new_state])

        current_q = q_table[state + (action,)]

        new_q = current_q + learning_rate * (
            reward + discount_factor * best_future_q - current_q
        )

        q_table[state + (action,)] = new_q

        state = new_state

print("Training Finished!")

# TEST AI
state, _ = env.reset()

state = discretize_state(state)

done = False

while not done:

    action = np.argmax(q_table[state])

    new_state, reward, terminated, truncated, _ = env.step(action)

    state = discretize_state(new_state)

    done = terminated or truncated

    time.sleep(0.02)

print("AI Finished!")
env.close()