import gymnasium as gym
import time

# Create environment
env = gym.make("CartPole-v1", render_mode="human")

# Start environment
state, _ = env.reset()

# Run simulation
for step in range(500):

    # Random action
    action = env.action_space.sample()

    # Perform action
    state, reward, terminated, truncated, _ = env.step(action)

    # Slow down animation
    time.sleep(0.02)

    # Restart if failed
    if terminated or truncated:
        print("Pole Fell! Restarting...")
        state, _ = env.reset()

# Close environment
env.close()