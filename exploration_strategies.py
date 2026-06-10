import numpy as np
from typing import Tuple, List, Dict
from energy_management_env import VoltSphereEnvironment


class EpsilonGreedyExplorer:
    """Epsilon-Greedy exploration strategy."""
    
    def __init__(self, env: VoltSphereEnvironment, epsilon: float = 0.1):
        """Initialize epsilon-greedy explorer.
        
        Args:
            env: VoltSphere environment
            epsilon: Exploration rate (0-1)
        """
        self.env = env
        self.epsilon = epsilon
        self.Q = np.zeros((env.num_states, env.num_actions))
        self.visit_counts = np.zeros((env.num_states, env.num_actions))
        self.episode_rewards = []
        self.episode_steps = []
    
    def select_action(self, state: int) -> int:
        """Select action using epsilon-greedy strategy.
        
        Args:
            state: Current state
            
        Returns:
            Action index
        """
        if np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(self.env.num_actions)
        else:
            # Exploit: best known action
            return np.argmax(self.Q[state])
    
    def train(self, episodes: int = 100, max_steps: int = 100, 
              alpha: float = 0.1, gamma: float = 0.95) -> Dict:
        """Train using Q-learning with epsilon-greedy exploration.
        
        Args:
            episodes: Number of episodes
            max_steps: Maximum steps per episode
            alpha: Learning rate
            gamma: Discount factor
            
        Returns:
            Training statistics
        """
        self.Q = np.zeros((self.env.num_states, self.env.num_actions))
        self.visit_counts = np.zeros((self.env.num_states, self.env.num_actions))
        self.episode_rewards = []
        self.episode_steps = []
        
        for episode in range(episodes):
            state = self.env.reset()
            episode_reward = 0
            steps = 0
            
            for step in range(max_steps):
                # Select and execute action
                action = self.select_action(state)
                next_state, reward, done = self.env.step(action)
                
                # Q-learning update
                best_next_action = np.argmax(self.Q[next_state])
                td_target = reward + gamma * self.Q[next_state, best_next_action]
                td_error = td_target - self.Q[state, action]
                self.Q[state, action] += alpha * td_error
                
                self.visit_counts[state, action] += 1
                episode_reward += reward
                steps += 1
                
                if done:
                    break
                
                state = next_state
            
            self.episode_rewards.append(episode_reward)
            self.episode_steps.append(steps)
        
        return {
            'algorithm': 'Epsilon-Greedy',
            'epsilon': self.epsilon,
            'episodes': episodes,
            'total_reward': sum(self.episode_rewards),
            'avg_reward': np.mean(self.episode_rewards),
            'avg_steps': np.mean(self.episode_steps),
            'Q': self.Q.copy()
        }
    
    def get_policy(self) -> np.ndarray:
        """Extract greedy policy from Q-values."""
        return np.argmax(self.Q, axis=1)


class UCBExplorer:
    """Upper Confidence Bound (UCB) exploration strategy."""
    
    def __init__(self, env: VoltSphereEnvironment, c: float = 1.0):
        """Initialize UCB explorer.
        
        Args:
            env: VoltSphere environment
            c: Exploration constant
        """
        self.env = env
        self.c = c
        self.Q = np.zeros((env.num_states, env.num_actions))
        self.visit_counts = np.zeros((env.num_states, env.num_actions))
        self.episode_rewards = []
        self.episode_steps = []
        self.state_visit_counts = np.zeros(env.num_states)
    
    def select_action(self, state: int, t: int = 1) -> int:
        """Select action using UCB strategy.
        
        Args:
            state: Current state
            t: Total number of steps taken
            
        Returns:
            Action index
        """
        # Ensure at least one visit to each action in this state
        if self.state_visit_counts[state] < self.env.num_actions:
            # Try unvisited actions first
            unvisited = np.where(self.visit_counts[state] == 0)[0]
            if len(unvisited) > 0:
                return unvisited[0]
        
        # Calculate UCB values
        ucb_values = np.zeros(self.env.num_actions)
        safe_visits = np.maximum(self.visit_counts[state], 1)
        
        for a in range(self.env.num_actions):
            exploitation = self.Q[state, a]
            exploration = self.c * np.sqrt(np.log(t) / safe_visits[a])
            ucb_values[a] = exploitation + exploration
        
        return np.argmax(ucb_values)
    
    def train(self, episodes: int = 100, max_steps: int = 100,
              alpha: float = 0.1, gamma: float = 0.95) -> Dict:
        """Train using Q-learning with UCB exploration.
        
        Args:
            episodes: Number of episodes
            max_steps: Maximum steps per episode
            alpha: Learning rate
            gamma: Discount factor
            
        Returns:
            Training statistics
        """
        self.Q = np.zeros((self.env.num_states, self.env.num_actions))
        self.visit_counts = np.zeros((self.env.num_states, self.env.num_actions))
        self.state_visit_counts = np.zeros(self.env.num_states)
        self.episode_rewards = []
        self.episode_steps = []
        
        global_step = 0
        
        for episode in range(episodes):
            state = self.env.reset()
            episode_reward = 0
            steps = 0
            
            for step in range(max_steps):
                global_step += 1
                
                # Select and execute action
                action = self.select_action(state, global_step)
                next_state, reward, done = self.env.step(action)
                
                # Q-learning update
                best_next_action = np.argmax(self.Q[next_state])
                td_target = reward + gamma * self.Q[next_state, best_next_action]
                td_error = td_target - self.Q[state, action]
                self.Q[state, action] += alpha * td_error
                
                self.visit_counts[state, action] += 1
                self.state_visit_counts[state] += 1
                episode_reward += reward
                steps += 1
                
                if done:
                    break
                
                state = next_state
            
            self.episode_rewards.append(episode_reward)
            self.episode_steps.append(steps)
        
        return {
            'algorithm': 'UCB',
            'c': self.c,
            'episodes': episodes,
            'total_reward': sum(self.episode_rewards),
            'avg_reward': np.mean(self.episode_rewards),
            'avg_steps': np.mean(self.episode_steps),
            'Q': self.Q.copy()
        }
    
    def get_policy(self) -> np.ndarray:
        """Extract greedy policy from Q-values."""
        return np.argmax(self.Q, axis=1)
