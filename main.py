from src.config import print_config
from src.model_manager import ModelManager


def main():
    print_config()

    print("\nInitializing VPR system...")

    model_manager = ModelManager()

    print("\nVPR system initialized successfully.")
    print("Registered models:", model_manager.list_models())

    print("\nThe system is ready for model integration.")


if __name__ == "__main__":
    main()