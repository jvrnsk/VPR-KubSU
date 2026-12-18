
from src.experiment import VPRExperiment
from src.evaluation import evaluate_experiment


def main():

    model_name = "salad_dinov2"

    print("=" * 60)
    print("VPR-KubSU: SINGLE MODEL EXPERIMENT")
    print("=" * 60)

    print(f"Model: {model_name}")

    experiment = VPRExperiment(
        model_name=model_name
    )

    experiment.run()

    print("\n" + "=" * 60)
    print("EVALUATING SALAD")
    print("=" * 60)

    evaluate_experiment(model_name)

    print("\nSALAD EXPERIMENT COMPLETED.")


if __name__ == "__main__":
    main()
