"""Trainer implementations for trading RL agents."""

from trading_rl.trainers.base import BaseTrainer
from trading_rl.trainers.ddpg import DDPGTrainer
from trading_rl.trainers.linear_trainer import LinearTrainer
from trading_rl.trainers.ppo import PPOTrainer, PPOTrainerContinuous
from trading_rl.trainers.random_trainer import RandomTrainer
from trading_rl.trainers.recurrent_ppo import RecurrentPPOTrainer
from trading_rl.trainers.registry import TrainerRegistry
from trading_rl.trainers.sac import SACTrainer
from trading_rl.trainers.td3 import TD3Loss, TD3Trainer

__all__ = [
    "BaseTrainer",
    "DDPGTrainer",
    "LinearTrainer",
    "PPOTrainer",
    "PPOTrainerContinuous",
    "RandomTrainer",
    "RecurrentPPOTrainer",
    "SACTrainer",
    "TD3Loss",
    "TD3Trainer",
    "TrainerRegistry",
]
