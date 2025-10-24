"""
Main execution script for Gait Classification System
Provides command-line interface for training, evaluation, and inference
"""

import argparse
import os
import sys
import numpy as np

from data_loader import GaitDataLoader, print_dataset_info
from train import GaitTrainer
from evaluation import GaitEvaluator
from inference import create_inference_pipeline


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Gait Classification System for Neurodegenerative Diseases'
    )

    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Path to gait dataset directory'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default='./outputs',
        help='Directory to save outputs (default: ./outputs)'
    )

    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'evaluate', 'inference', 'full'],
        default='full',
        help='Execution mode (default: full)'
    )

    parser.add_argument(
        '--model_path',
        type=str,
        default=None,
        help='Path to saved model (for evaluation/inference)'
    )

    parser.add_argument(
        '--n_folds',
        type=int,
        default=5,
        help='Number of cross-validation folds (default: 5)'
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Maximum training epochs (default: 100)'
    )

    parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        help='Batch size for training (default: 16)'
    )

    parser.add_argument(
        '--learning_rate',
        type=float,
        default=0.001,
        help='Initial learning rate (default: 0.001)'
    )

    parser.add_argument(
        '--no_augmentation',
        action='store_true',
        help='Disable data augmentation'
    )

    parser.add_argument(
        '--no_attention',
        action='store_true',
        help='Disable attention mechanism in model'
    )

    parser.add_argument(
        '--random_seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )

    return parser.parse_args()


def train_model(args):
    """Train the model"""
    print("\n" + "="*80)
    print("GAIT CLASSIFICATION - TRAINING MODE")
    print("="*80)

    # Print dataset info
    print_dataset_info(args.data_dir)

    # Model configuration
    model_config = {
        'use_attention': not args.no_attention,
        'learning_rate': args.learning_rate,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'patience': 15
    }

    print("\nModel Configuration:")
    for key, value in model_config.items():
        print(f"  {key}: {value}")

    # Create trainer
    trainer = GaitTrainer(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        use_augmentation=not args.no_augmentation,
        n_folds=args.n_folds,
        random_seed=args.random_seed
    )

    # Run cross-validation
    print("\n" + "="*80)
    print("STARTING CROSS-VALIDATION")
    print("="*80)
    cv_results = trainer.cross_validate(model_config)

    # Train final model
    print("\n" + "="*80)
    print("TRAINING FINAL MODEL")
    print("="*80)
    final_model = trainer.train_final_model(model_config)

    # Save preprocessor
    import pickle
    preprocessor_path = os.path.join(args.output_dir, 'preprocessor.pkl')
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(trainer.preprocessor, f)
    print(f"\nPreprocessor saved to: {preprocessor_path}")

    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"\nOutputs saved to: {args.output_dir}")
    print(f"  - Final model: {os.path.join(args.output_dir, 'final_model.h5')}")
    print(f"  - Preprocessor: {preprocessor_path}")
    print(f"  - CV results: {os.path.join(args.output_dir, 'cv_results.json')}")

    return cv_results, final_model


def evaluate_model(args):
    """Evaluate the model"""
    print("\n" + "="*80)
    print("GAIT CLASSIFICATION - EVALUATION MODE")
    print("="*80)

    # Check if model path provided
    if args.model_path is None:
        args.model_path = os.path.join(args.output_dir, 'final_model.h5')

    if not os.path.exists(args.model_path):
        print(f"\nError: Model not found at {args.model_path}")
        print("Please train the model first or provide correct model path.")
        sys.exit(1)

    # Load data
    loader = GaitDataLoader(args.data_dir)
    time_series, labels, demographics = loader.load_all_data()

    # Create inference pipeline
    preprocessor_path = os.path.join(args.output_dir, 'preprocessor.pkl')
    classifier = create_inference_pipeline(
        args.model_path, args.data_dir, preprocessor_path
    )

    # Make predictions
    print("\nGenerating predictions...")
    predicted_classes, probabilities = classifier.predict_batch(
        time_series, demographics
    )

    # Evaluate
    evaluator = GaitEvaluator(loader.get_class_names())
    eval_dir = os.path.join(args.output_dir, 'evaluation')
    metrics = evaluator.generate_report(
        labels, predicted_classes, probabilities,
        output_dir=eval_dir
    )

    print(f"\nEvaluation complete. Results saved to: {eval_dir}")

    return metrics


def run_inference(args):
    """Run inference on test data"""
    print("\n" + "="*80)
    print("GAIT CLASSIFICATION - INFERENCE MODE")
    print("="*80)

    # Check if model path provided
    if args.model_path is None:
        args.model_path = os.path.join(args.output_dir, 'final_model.h5')

    if not os.path.exists(args.model_path):
        print(f"\nError: Model not found at {args.model_path}")
        print("Please train the model first or provide correct model path.")
        sys.exit(1)

    # Load data (for testing)
    loader = GaitDataLoader(args.data_dir)
    time_series, labels, demographics = loader.load_all_data()

    # Create inference pipeline
    preprocessor_path = os.path.join(args.output_dir, 'preprocessor.pkl')
    classifier = create_inference_pipeline(
        args.model_path, args.data_dir, preprocessor_path
    )

    # Run inference on a few samples
    print("\nRunning inference on sample data...")
    n_samples = min(5, len(time_series))

    for i in range(n_samples):
        test_ts = time_series[i]
        test_demo = {
            'age': demographics.iloc[i]['age'],
            'height': demographics.iloc[i]['height'],
            'weight': demographics.iloc[i]['weight'],
            'gender': demographics.iloc[i]['gender'],
            'gait_speed': demographics.iloc[i]['gait_speed'],
            'duration_severity': demographics.iloc[i]['duration_severity']
        }

        result = classifier.predict_with_confidence(test_ts, test_demo)

        print(f"\n{'-'*60}")
        print(f"Sample {i+1}")
        print(f"{'-'*60}")
        print(f"True Label:      {loader.get_class_names()[labels[i]]}")
        print(f"Predicted:       {result['predicted_class']}")
        print(f"Confidence:      {result['confidence']:.2%}")
        print(f"Top 3 Predictions:")
        for j, pred in enumerate(result['top3_predictions'], 1):
            print(f"  {j}. {pred['class']}: {pred['probability']:.2%}")


def run_full_pipeline(args):
    """Run complete pipeline: training, evaluation, and inference"""
    print("\n" + "="*80)
    print("GAIT CLASSIFICATION - FULL PIPELINE")
    print("="*80)

    # 1. Training
    print("\n[Step 1/3] Training...")
    cv_results, final_model = train_model(args)

    # 2. Evaluation
    print("\n[Step 2/3] Evaluation...")
    metrics = evaluate_model(args)

    # 3. Inference
    print("\n[Step 3/3] Inference...")
    run_inference(args)

    print("\n" + "="*80)
    print("FULL PIPELINE COMPLETE")
    print("="*80)


def main():
    """Main execution function"""
    args = parse_args()

    # Validate data directory
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory not found: {args.data_dir}")
        sys.exit(1)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Run selected mode
    try:
        if args.mode == 'train':
            train_model(args)
        elif args.mode == 'evaluate':
            evaluate_model(args)
        elif args.mode == 'inference':
            run_inference(args)
        elif args.mode == 'full':
            run_full_pipeline(args)
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
