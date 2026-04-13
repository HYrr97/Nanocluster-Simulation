import numpy as np

class SimpleBeamEnv:
    def __init__(self):
        # hidden true alignment (unknown to agent)
        self.y0 = 1.0
        self.theta0 = -2.0

        self.y = 0.0
        self.theta = 0.0
        self.step_count = 0
        self.max_steps = 100

    def set_origin(self, y0, theta0):
        self.y0 = y0
        self.theta0 = theta0

    def reset(self):
        self.y = np.random.uniform(-5, 5)
        self.theta = np.random.uniform(-5, 5)
        self.step_count = 0
        return np.array([self.y, self.theta])

    def step(self, action):
        # actions: 0=up, 1=down, 2=rotate+, 3=rotate-
        if action == 0:
            self.y += 0.2
        elif action == 1:
            self.y -= 0.2
        elif action == 2:
            self.theta += 0.3
        elif action == 3:
            self.theta -= 0.3

        # compute signal (THIS IS THE SIMULATION)
        signal = np.exp(-((self.y - self.y0)**2 + (self.theta - self.theta0)**2))

        # add noise
        signal += np.random.normal(0, 0.05)

        reward = signal

        self.step_count += 1
        done = self.step_count >= self.max_steps

        return np.array([self.y, self.theta]), reward, done, {}

def main():
    env = SimpleBeamEnv()
    state = env.reset()

    print("Initial state:", state)

    for step in range(10):
        action = np.random.randint(4)  # random action
        next_state, reward, done, _ = env.step(action)

        print(f"Step {step}")
        print("  Action:", action)
        print("  State:", next_state)
        print("  Reward:", reward)

        if done:
            break


if __name__ == "__main__":
    main()