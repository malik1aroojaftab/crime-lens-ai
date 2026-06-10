import numpy as np
from typing import Tuple, Dict, List
from energy_management_env import VoltSphereEnvironment, Action, EnergyState


class PolicyEvaluator:
    """Evaluates policies using dynamic programming."""
    
    def __init__(self, env: VoltSphereEnvironment, gamma: float = 0.95):
        """Initialize policy evaluator.
        
        Args:
            env: VoltSphere environment
            gamma: Discount factor
        """
        self.env = env
        self.gamma = gamma
        self.V = np.zeros(env.num_states)
        self.policy = np.ones((env.num_states, env.num_actions)) / env.num_actions
    
    def evaluate_policy(self, policy: np.ndarray, theta: float = 1e-6, 
                       max_iterations: int = 1000) -> np.ndarray:
        """Evaluate a given policy using iterative method.
        
        Args:
            policy: Policy matrix [states x actions]
            theta: Convergence threshold
            max_iterations: Maximum number of iterations
            
        Returns:
            Value function for the policy
        """
        V = np.zeros(self.env.num_states)
        
        for iteration in range(max_iterations):
            delta = 0
            
            for s in range(self.env.num_states):
                v = V[s]
                # Calculate expected value under current policy
                V[s] = 0
                for a in range(self.env.num_actions):
                    # Expected immediate reward
                    immediate_reward = self.env.R[s, a]
                    # Expected future reward
                    future_reward = np.dot(self.env.P[s, a], V)
                    V[s] += policy[s, a] * (immediate_reward + self.gamma * future_reward)
                
                delta = max(delta, abs(v - V[s]))
            
            if delta < theta:
                break
        
        self.V = V
        return V
    
    def evaluate_deterministic_policy(self, policy: np.ndarray, 
                                     theta: float = 1e-6,
                                     max_iterations: int = 1000) -> np.ndarray:
        """Evaluate a deterministic policy (one action per state).
        
        Args:
            policy: Deterministic policy [states] with action indices
            theta: Convergence threshold
            max_iterations: Maximum iterations
            
        Returns:
            Value function
        """
        V = np.zeros(self.env.num_states)
        
        for iteration in range(max_iterations):
            delta = 0
            
            for s in range(self.env.num_states):
                v = V[s]
                a = policy[s]
                immediate_reward = self.env.R[s, a]
                future_reward = np.dot(self.env.P[s, a], V)
                V[s] = immediate_reward + self.gamma * future_reward
                delta = max(delta, abs(v - V[s]))
            
            if delta < theta:
                break
        
        self.V = V
        return V


class PolicyIterator:
    """Implements Policy Iteration algorithm."""
    
    def __init__(self, env: VoltSphereEnvironment, gamma: float = 0.95):
        """Initialize policy iterator.
        
        Args:
            env: VoltSphere environment
            gamma: Discount factor
        """
        self.env = env
        self.gamma = gamma
        self.evaluator = PolicyEvaluator(env, gamma)
        self.policy = np.ones((env.num_states, env.num_actions)) / env.num_actions
        self.V = np.zeros(env.num_states)
        self.iteration_history = []
    
    def iterate(self, theta: float = 1e-6, max_iterations: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """Run policy iteration algorithm.
        
        Args:
            theta: Convergence threshold for policy evaluation
            max_iterations: Maximum policy iterations
            
        Returns:
            Final policy and value function
        """
        policy_stable = False
        iteration = 0
        
        while not policy_stable and iteration < max_iterations:
            # Policy Evaluation
            self.V = self.evaluator.evaluate_policy(self.policy, theta)
            
            # Policy Improvement
            policy_stable = True
            new_policy = np.zeros_like(self.policy)
            
            for s in range(self.env.num_states):
                # Find best action(s) for this state
                q_values = np.zeros(self.env.num_actions)
                
                for a in range(self.env.num_actions):
                    immediate_reward = self.env.R[s, a]
                    future_reward = np.dot(self.env.P[s, a], self.V)
                    q_values[a] = immediate_reward + self.gamma * future_reward
                
                # Find best actions
                best_action = np.argmax(q_values)
                new_policy[s, best_action] = 1.0
                
                # Check if policy changed
                if np.argmax(self.policy[s]) != best_action:
                    policy_stable = False
            
            self.policy = new_policy
            self.iteration_history.append({
                'iteration': iteration,
                'policy': self.policy.copy(),
                'value': self.V.copy(),
                'stable': policy_stable
            })
            
            iteration += 1
        
        return self.policy, self.V
    
    def get_deterministic_policy(self) -> np.ndarray:
        """Extract deterministic policy from stochastic policy."""
        return np.argmax(self.policy, axis=1)


class ValueIterator:
    """Implements Value Iteration algorithm."""
    
    def __init__(self, env: VoltSphereEnvironment, gamma: float = 0.95):
        """Initialize value iterator.
        
        Args:
            env: VoltSphere environment
            gamma: Discount factor
        """
        self.env = env
        self.gamma = gamma
        self.V = np.zeros(env.num_states)
        self.policy = np.zeros(env.num_states, dtype=int)
        self.iteration_history = []
    
    def iterate(self, theta: float = 1e-6, max_iterations: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """Run value iteration algorithm.
        
        Args:
            theta: Convergence threshold
            max_iterations: Maximum iterations
            
        Returns:
            Optimal value function and policy
        """
        iteration = 0
        
        while iteration < max_iterations:
            delta = 0
            V_old = self.V.copy()
            
            for s in range(self.env.num_states):
                # Find best action for this state
                q_values = np.zeros(self.env.num_actions)
                
                for a in range(self.env.num_actions):
                    immediate_reward = self.env.R[s, a]
                    future_reward = np.dot(self.env.P[s, a], self.V)
                    q_values[a] = immediate_reward + self.gamma * future_reward
                
                self.V[s] = np.max(q_values)
                delta = max(delta, abs(V_old[s] - self.V[s]))
            
            self.iteration_history.append({
                'iteration': iteration,
                'value': self.V.copy(),
                'delta': delta
            })
            
            if delta < theta:
                break
            
            iteration += 1
        
        # Extract optimal policy
        self._extract_policy()
        
        return self.V, self.policy
    
    def _extract_policy(self):
        """Extract deterministic policy from optimal value function."""
        for s in range(self.env.num_states):
            q_values = np.zeros(self.env.num_actions)
            
            for a in range(self.env.num_actions):
                immediate_reward = self.env.R[s, a]
                future_reward = np.dot(self.env.P[s, a], self.V)
                q_values[a] = immediate_reward + self.gamma * future_reward
            
            self.policy[s] = np.argmax(q_values)
