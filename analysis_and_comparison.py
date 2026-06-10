import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from energy_management_env import VoltSphereEnvironment, Action, EnergyState
from policy_algorithms import PolicyEvaluator, PolicyIterator, ValueIterator
from exploration_strategies import EpsilonGreedyExplorer, UCBExplorer


class PolicyAnalyzer:
    """Analyzes and compares different policies."""
    
    def __init__(self, env: VoltSphereEnvironment):
        self.env = env
        self.results = {}
    
    def evaluate_policy_convergence(self, policy: np.ndarray, 
                                   max_iterations: int = 1000) -> Tuple[np.ndarray, List[float]]:
        """Evaluate policy and track value convergence.
        
        Args:
            policy: Policy to evaluate
            max_iterations: Maximum evaluation iterations
            
        Returns:
            Final value function and convergence history
        """
        evaluator = PolicyEvaluator(self.env)
        V = np.zeros(self.env.num_states)
        convergence_history = []
        
        for iteration in range(max_iterations):
            V_old = V.copy()
            V = evaluator.evaluate_policy(policy, max_iterations=1)
            convergence_history.append(np.max(np.abs(V - V_old)))
            
            if convergence_history[-1] < 1e-6:
                break
        
        return V, convergence_history
    
    def simulate_policy(self, policy: np.ndarray, episodes: int = 100,
                       max_steps: int = 100) -> Dict:
        """Simulate policy execution.
        
        Args:
            policy: Deterministic policy [states]
            episodes: Number of episodes
            max_steps: Maximum steps per episode
            
        Returns:
            Simulation statistics
        """
        episode_rewards = []
        episode_steps = []
        state_visits = np.zeros(self.env.num_states)
        action_visits = np.zeros(self.env.num_actions)
        
        for episode in range(episodes):
            state = self.env.reset()
            episode_reward = 0
            steps = 0
            
            for step in range(max_steps):
                action = policy[state]
                next_state, reward, done = self.env.step(action)
                
                state_visits[state] += 1
                action_visits[action] += 1
                episode_reward += reward
                steps += 1
                
                if done:
                    break
                
                state = next_state
            
            episode_rewards.append(episode_reward)
            episode_steps.append(steps)
        
        return {
            'episode_rewards': episode_rewards,
            'episode_steps': episode_steps,
            'avg_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'total_reward': sum(episode_rewards),
            'avg_steps': np.mean(episode_steps),
            'state_visits': state_visits,
            'action_visits': action_visits
        }
    
    def compare_algorithms(self, gamma: float = 0.95) -> Dict:
        """Compare Policy Iteration and Value Iteration.
        
        Args:
            gamma: Discount factor
            
        Returns:
            Comparison results
        """
        # Policy Iteration
        pi = PolicyIterator(self.env, gamma)
        pi_policy, pi_value = pi.iterate()
        pi_det_policy = pi.get_deterministic_policy()
        pi_stats = self.simulate_policy(pi_det_policy)
        
        # Value Iteration
        vi = ValueIterator(self.env, gamma)
        vi_value, vi_policy = vi.iterate()
        vi_stats = self.simulate_policy(vi_policy)
        
        return {
            'policy_iteration': {
                'policy': pi_det_policy,
                'value': pi_value,
                'stats': pi_stats,
                'iterations': len(pi.iteration_history)
            },
            'value_iteration': {
                'policy': vi_policy,
                'value': vi_value,
                'stats': vi_stats,
                'iterations': len(vi.iteration_history)
            }
        }
    
    def compare_exploration_strategies(self, episodes: int = 200, 
                                      max_steps: int = 100) -> Dict:
        """Compare epsilon-greedy and UCB exploration.
        
        Args:
            episodes: Training episodes
            max_steps: Maximum steps per episode
            
        Returns:
            Exploration strategy comparison
        """
        results = {}
        
        # Test different epsilon values
        epsilons = [0.05, 0.1, 0.2]
        for epsilon in epsilons:
            explorer = EpsilonGreedyExplorer(self.env, epsilon=epsilon)
            stats = explorer.train(episodes=episodes, max_steps=max_steps)
            policy = explorer.get_policy()
            sim_stats = self.simulate_policy(policy, episodes=100)
            
            results[f'epsilon_greedy_{epsilon}'] = {
                'training_stats': stats,
                'simulation_stats': sim_stats,
                'policy': policy
            }
        
        # Test different UCB constants
        c_values = [0.5, 1.0, 2.0]
        for c in c_values:
            explorer = UCBExplorer(self.env, c=c)
            stats = explorer.train(episodes=episodes, max_steps=max_steps)
            policy = explorer.get_policy()
            sim_stats = self.simulate_policy(policy, episodes=100)
            
            results[f'ucb_{c}'] = {
                'training_stats': stats,
                'simulation_stats': sim_stats,
                'policy': policy
            }
        
        return results
    
    def print_policy_summary(self, policy: np.ndarray, policy_name: str):
        """Print human-readable policy summary."""
        print(f"\n{'='*60}")
        print(f"Policy: {policy_name}")
        print(f"{'='*60}")
        
        for state in range(self.env.num_states):
            action = policy[state]
            state_name = self.env.get_state_name(state)
            action_name = self.env.get_action_name(action)
            print(f"State {state} ({state_name:15}): Action {action} ({action_name})")
    
    def print_comparison_results(self, results: Dict):
        """Print formatted comparison results."""
        print(f"\n{'='*80}")
        print("POLICY ITERATION vs VALUE ITERATION COMPARISON")
        print(f"{'='*80}")
        
        for algo_name, algo_results in results.items():
            print(f"\n{algo_name.upper()}")
            print("-" * 40)
            print(f"Iterations to convergence: {algo_results['iterations']}")
            print(f"Average episode reward: {algo_results['stats']['avg_reward']:.4f}")
            print(f"Total cumulative reward: {algo_results['stats']['total_reward']:.4f}")
            print(f"Reward std deviation: {algo_results['stats']['std_reward']:.4f}")
            print(f"Average steps per episode: {algo_results['stats']['avg_steps']:.2f}")
            print(f"\nValue Function:")
            for state in range(len(algo_results['value'])):
                state_name = self.env.get_state_name(state)
                print(f"  V({state} - {state_name:15}): {algo_results['value'][state]:8.4f}")
    
    def print_exploration_comparison(self, results: Dict):
        """Print formatted exploration strategy comparison."""
        print(f"\n{'='*80}")
        print("EXPLORATION STRATEGY COMPARISON")
        print(f"{'='*80}")
        
        for strategy_name, strategy_results in sorted(results.items()):
            train_stats = strategy_results['training_stats']
            sim_stats = strategy_results['simulation_stats']
            
            print(f"\n{strategy_name.upper()}")
            print("-" * 40)
            print(f"Algorithm: {train_stats['algorithm']}")
            if 'epsilon' in train_stats:
                print(f"Epsilon: {train_stats['epsilon']}")
            if 'c' in train_stats:
                print(f"UCB constant (c): {train_stats['c']}")
            print(f"\nTraining Performance:")
            print(f"  Total training reward: {train_stats['total_reward']:.4f}")
            print(f"  Avg training episode reward: {train_stats['avg_reward']:.4f}")
            print(f"  Avg training episode steps: {train_stats['avg_steps']:.2f}")
            print(f"\nSimulation Performance:")
            print(f"  Avg simulation reward: {sim_stats['avg_reward']:.4f}")
            print(f"  Simulation reward std: {sim_stats['std_reward']:.4f}")
            print(f"  Total simulation reward: {sim_stats['total_reward']:.4f}")


class Visualizer:
    """Creates visualizations for policy analysis."""
    
    @staticmethod
    def plot_convergence(vi_history: List[Dict], pi_history: List[Dict], 
                        title: str = "Algorithm Convergence Comparison"):
        """Plot convergence of value iteration and policy iteration."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Value Iteration convergence
        deltas = [h['delta'] for h in vi_history]
        axes[0].semilogy(deltas, label='Value Iteration', linewidth=2)
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('Delta (log scale)')
        axes[0].set_title('Value Iteration Convergence')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # Policy Iteration convergence
        stable_iter = next((i for i, h in enumerate(pi_history) if h['stable']), len(pi_history))
        axes[1].axvline(x=stable_iter, color='red', linestyle='--', label=f'Convergence at iteration {stable_iter}')
        axes[1].set_xlabel('Iteration')
        axes[1].set_ylabel('Policy Stable')
        axes[1].set_title('Policy Iteration Convergence')
        axes[1].set_ylim([-0.1, 1.1])
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_reward_comparison(results: Dict, title: str = "Algorithm Performance Comparison"):
        """Plot reward comparison across algorithms."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        algorithms = list(results.keys())
        avg_rewards = [results[algo]['stats']['avg_reward'] for algo in algorithms]
        total_rewards = [results[algo]['stats']['total_reward'] for algo in algorithms]
        
        # Average reward per episode
        axes[0].bar(algorithms, avg_rewards, color=['blue', 'green'])
        axes[0].set_ylabel('Average Reward')
        axes[0].set_title('Avg Reward per Episode')
        axes[0].tick_params(axis='x', rotation=45)
        for i, v in enumerate(avg_rewards):
            axes[0].text(i, v, f'{v:.2f}', ha='center', va='bottom')
        
        # Total cumulative reward
        axes[1].bar(algorithms, total_rewards, color=['blue', 'green'])
        axes[1].set_ylabel('Total Cumulative Reward')
        axes[1].set_title('Total Cumulative Reward (100 episodes)')
        axes[1].tick_params(axis='x', rotation=45)
        for i, v in enumerate(total_rewards):
            axes[1].text(i, v, f'{v:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_exploration_performance(results: Dict, metric: str = 'avg_reward'):
        """Plot exploration strategy performance."""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Epsilon-greedy results
        eps_names = sorted([k for k in results.keys() if 'epsilon' in k])
        eps_values = [results[name]['training_stats']['avg_reward'] for name in eps_names]
        eps_labels = [name.replace('epsilon_greedy_', 'ε=') for name in eps_names]
        
        axes[0].plot(eps_labels, eps_values, marker='o', linewidth=2, markersize=8, label='Training')
        axes[0].set_xlabel('Epsilon Value')
        axes[0].set_ylabel('Average Reward')
        axes[0].set_title('Epsilon-Greedy Performance')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # UCB results
        ucb_names = sorted([k for k in results.keys() if 'ucb' in k])
        ucb_values = [results[name]['training_stats']['avg_reward'] for name in ucb_names]
        ucb_labels = [name.replace('ucb_', 'c=') for name in ucb_names]
        
        axes[1].plot(ucb_labels, ucb_values, marker='s', linewidth=2, markersize=8, label='Training')
        axes[1].set_xlabel('UCB Constant (c)')
        axes[1].set_ylabel('Average Reward')
        axes[1].set_title('UCB Exploration Performance')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_episode_rewards(episode_rewards: List[float], 
                            title: str = "Episode Rewards Over Training",
                            window: int = 10):
        """Plot episode rewards with moving average."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(episode_rewards, alpha=0.3, label='Raw Rewards')
        
        # Moving average
        if len(episode_rewards) >= window:
            moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(episode_rewards)), moving_avg, 
                   linewidth=2, label=f'{window}-Episode Moving Avg')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Cumulative Reward')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
