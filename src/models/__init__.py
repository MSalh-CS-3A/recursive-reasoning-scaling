"""Model interface shared by all maze path predictors."""

from src.models.interface import ModelContractError, check_model_contract, select_iterations

__all__ = ["ModelContractError", "check_model_contract", "select_iterations"]
