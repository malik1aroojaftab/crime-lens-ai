import numpy as np
from enum import Enum
from typing import Tuple, Dict, List
import random


class EnergyState(Enum):
    """Represents different energy demand and environmental states."""
    LOW_DEMAND = 0       # Low occupancy, mild weather
    MEDIUM_DEMAND = 1    # Moderate occupancy, normal weather
    HIGH_DEMAND = 2      # High occupancy, extreme weather
    PEAK_DEMAND = 3      # Critical demand, emergency conditions


class Action(Enum):
    """Available control actions for the smart building."""
    MAINTAIN = 0         # Keep current settings
    REDUCE_COOLING = 1   # Reduce AC to save energy
    REDUCE_LIGHTING = 2  # Dim lights for efficiency
    POWER_SAVING = 3     # Activate power-saving mode
    INCREASE_COOLING = 4 # Boost AC for comfort


class VoltSphereEnvironment:
    """Smart building energy management environment for RL training."""
    
    def __init__(self, seed: int = None):
        """Initialize the environment.
        
        Args:
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        self.num_states = len(EnergyState)
        self.num_actions = len(Action)
        self.current_state = EnergyState.MEDIUM_DEMAND
        self.step_count = 0
        self.max_steps = 1000
        
        # Build state transition matrix and reward matrix
        self._build_dynamics()
    
    def _build_dynamics(self):
        """Build state transition probabilities and reward structures."""
        # Transition matrix: P[state][action][next_state] = probability
        self.P = np.zeros((self.num_states, self.num_actions, self.num_states))
        
        # Reward matrix: R[state][action] = reward
        self.R = np.zeros((self.num_states, self.num_actions))
        
        # Define transitions and rewards for each state-action pair
        for state in EnergyState:
            for action in Action:
                self._set_dynamics(state, action)
    
    def _set_dynamics(self, state: EnergyState, action: Action):
        """Set state transitions and rewards for a specific state-action pair.
        
        Energy Management Rules:
        - Efficient actions (reduce cooling/lighting, power saving) reduce energy cost
        - Aggressive actions (increase cooling) increase comfort but cost energy
        - Maintaining balance provides steady rewards
        """
        state_idx = state.value
        action_idx = action.value
        
        if state == EnergyState.LOW_DEMAND:
            if action == Action.MAINTAIN:
                self.P[state_idx, action_idx, EnergyState.LOW_DEMAND.value] = 0.8
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.2
                self.R[state_idx, action_idx] = 8.0
            elif action == Action.REDUCE_COOLING:
                self.P[state_idx, action_idx, EnergyState.LOW_DEMAND.value] = 0.9
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.1
                self.R[state_idx, action_idx] = 10.0  # Extra savings
            elif action == Action.REDUCE_LIGHTING:
                self.P[state_idx, action_idx, EnergyState.LOW_DEMAND.value] = 0.85
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.15
                self.R[state_idx, action_idx] = 9.0
            elif action == Action.POWER_SAVING:
                self.P[state_idx, action_idx, EnergyState.LOW_DEMAND.value] = 0.95
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.05
                self.R[state_idx, action_idx] = 12.0
            elif action == Action.INCREASE_COOLING:
                self.P[state_idx, action_idx, EnergyState.LOW_DEMAND.value] = 0.6
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.4
                self.R[state_idx, action_idx] = 2.0  # Low comfort need
        
        elif state == EnergyState.MEDIUM_DEMAND:
            if action == Action.MAINTAIN:
                self.P[state_idx, action_idx, EnergyState.LOW_DEMAND.value] = 0.2
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.6
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.2
                self.R[state_idx, action_idx] = 6.0
            elif action == Action.REDUCE_COOLING:
                self.P[state_idx, action_idx, EnergyState.LOW_DEMAND.value] = 0.3
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.5
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.2
                self.R[state_idx, action_idx] = 7.0
            elif action == Action.REDUCE_LIGHTING:
                self.P[state_idx, action_idx, EnergyState.LOW_DEMAND.value] = 0.25
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.55
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.2
                self.R[state_idx, action_idx] = 6.5
            elif action == Action.POWER_SAVING:
                self.P[state_idx, action_idx, EnergyState.LOW_DEMAND.value] = 0.4
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.4
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.2
                self.R[state_idx, action_idx] = 8.0
            elif action == Action.INCREASE_COOLING:
                self.P[state_idx, action_idx, EnergyState.LOW_DEMAND.value] = 0.1
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.6
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.3
                self.R[state_idx, action_idx] = 5.0
        
        elif state == EnergyState.HIGH_DEMAND:
            if action == Action.MAINTAIN:
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.3
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.5
                self.P[state_idx, action_idx, EnergyState.PEAK_DEMAND.value] = 0.2
                self.R[state_idx, action_idx] = 2.0
            elif action == Action.REDUCE_COOLING:
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.4
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.4
                self.P[state_idx, action_idx, EnergyState.PEAK_DEMAND.value] = 0.2
                self.R[state_idx, action_idx] = 3.0
            elif action == Action.REDUCE_LIGHTING:
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.35
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.45
                self.P[state_idx, action_idx, EnergyState.PEAK_DEMAND.value] = 0.2
                self.R[state_idx, action_idx] = 2.5
            elif action == Action.POWER_SAVING:
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.5
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.3
                self.P[state_idx, action_idx, EnergyState.PEAK_DEMAND.value] = 0.2
                self.R[state_idx, action_idx] = 4.0
            elif action == Action.INCREASE_COOLING:
                self.P[state_idx, action_idx, EnergyState.MEDIUM_DEMAND.value] = 0.1
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.4
                self.P[state_idx, action_idx, EnergyState.PEAK_DEMAND.value] = 0.5
                self.R[state_idx, action_idx] = 1.0
        
        elif state == EnergyState.PEAK_DEMAND:
            if action == Action.MAINTAIN:
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.4
                self.P[state_idx, action_idx, EnergyState.PEAK_DEMAND.value] = 0.6
                self.R[state_idx, action_idx] = -2.0
            elif action == Action.REDUCE_COOLING:
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.5
                self.P[state_idx, action_idx, EnergyState.PEAK_DEMAND.value] = 0.5
                self.R[state_idx, action_idx] = 0.0
            elif action == Action.REDUCE_LIGHTING:
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.45
                self.P[state_idx, action_idx, EnergyState.PEAK_DEMAND.value] = 0.55
                self.R[state_idx, action_idx] = -0.5
            elif action == Action.POWER_SAVING:
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.6
                self.P[state_idx, action_idx, EnergyState.PEAK_DEMAND.value] = 0.4
                self.R[state_idx, action_idx] = 2.0
            elif action == Action.INCREASE_COOLING:
                self.P[state_idx, action_idx, EnergyState.HIGH_DEMAND.value] = 0.2
                self.P[state_idx, action_idx, EnergyState.PEAK_DEMAND.value] = 0.8
                self.R[state_idx, action_idx] = -5.0
    
    def reset(self) -> int:
        """Reset environment to initial state."""
        self.current_state = EnergyState.MEDIUM_DEMAND
        self.step_count = 0
        return self.current_state.value
    
    def step(self, action: int) -> Tuple[int, float, bool]:
        """Execute one step in the environment.
        
        Args:
            action: Action index
            
        Returns:
            next_state, reward, done
        """
        action_enum = Action(action)
        state_idx = self.current_state.value
        
        # Get reward for current state-action
        reward = self.R[state_idx, action]
        
        # Sample next state from transition probabilities
        next_state_idx = np.random.choice(
            self.num_states,
            p=self.P[state_idx, action]
        )
        self.current_state = EnergyState(next_state_idx)
        self.step_count += 1
        
        done = self.step_count >= self.max_steps
        
        return next_state_idx, reward, done
    
    def get_state_name(self, state: int) -> str:
        """Get human-readable state name."""
        return EnergyState(state).name
    
    def get_action_name(self, action: int) -> str:
        """Get human-readable action name."""
        return Action(action).name
