"""
Inference Module
Load trained model and make predictions on new data
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
import os
from typing import Tuple, List, Dict
import pandas as pd

from preprocessor import GaitPreprocessor
from data_loader import GaitDataLoader


class GaitClassifier:
    """Inference class for gait classification"""

    def __init__(self, model_path: str, preprocessor_path: str = None):
        """
        Initialize classifier

        Args:
            model_path: Path to saved model
            preprocessor_path: Path to saved preprocessor (optional)
        """
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path

        # Load model
        print(f"Loading model from: {model_path}")
        self.model = keras.models.load_model(
            model_path,
            custom_objects={'AttentionLayer': self._get_attention_layer()}
        )

        # Load or create preprocessor
        if preprocessor_path and os.path.exists(preprocessor_path):
            print(f"Loading preprocessor from: {preprocessor_path}")
            with open(preprocessor_path, 'rb') as f:
                self.preprocessor = pickle.load(f)
        else:
            print("Creating new preprocessor (will need to fit on data)")
            self.preprocessor = GaitPreprocessor()

        self.class_names = ['Control', 'Huntington', 'Parkinson', 'ALS']

    def _get_attention_layer(self):
        """Get AttentionLayer class for model loading"""
        from model import AttentionLayer
        return AttentionLayer

    def predict_single(
        self,
        time_series: np.ndarray,
        demographics: Dict
    ) -> Tuple[int, np.ndarray, str]:
        """
        Predict class for a single sample

        Args:
            time_series: Time series array of shape (timesteps, features)
            demographics: Dictionary with demographic features
                         {'age', 'height', 'weight', 'gender', 'gait_speed', 'duration_severity'}

        Returns:
            predicted_class: Predicted class index
            probabilities: Class probabilities
            class_name: Predicted class name
        """
        # Prepare demographic DataFrame
        demo_df = pd.DataFrame([demographics])

        # Preprocess
        if not self.preprocessor.is_fitted:
            raise ValueError("Preprocessor not fitted. Please fit on training data first.")

        normalized_ts = self.preprocessor.normalize_time_series([time_series], fit=False)
        padded_ts, _ = self.preprocessor.pad_time_series(normalized_ts)
        demo_features = self.preprocessor.prepare_demographics(demo_df, fit=False)

        # Predict
        probabilities = self.model.predict([padded_ts, demo_features], verbose=0)[0]
        predicted_class = np.argmax(probabilities)
        class_name = self.class_names[predicted_class]

        return predicted_class, probabilities, class_name

    def predict_batch(
        self,
        time_series_list: List[np.ndarray],
        demographics_df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict classes for multiple samples

        Args:
            time_series_list: List of time series arrays
            demographics_df: DataFrame with demographic features

        Returns:
            predicted_classes: Array of predicted class indices
            probabilities: Array of class probabilities
        """
        if not self.preprocessor.is_fitted:
            raise ValueError("Preprocessor not fitted. Please fit on training data first.")

        # Preprocess
        normalized_ts = self.preprocessor.normalize_time_series(time_series_list, fit=False)
        padded_ts, _ = self.preprocessor.pad_time_series(normalized_ts)
        demo_features = self.preprocessor.prepare_demographics(demographics_df, fit=False)

        # Predict
        probabilities = self.model.predict([padded_ts, demo_features], verbose=0)
        predicted_classes = np.argmax(probabilities, axis=1)

        return predicted_classes, probabilities

    def predict_with_confidence(
        self,
        time_series: np.ndarray,
        demographics: Dict,
        confidence_threshold: float = 0.7
    ) -> Dict:
        """
        Predict with confidence assessment

        Args:
            time_series: Time series array
            demographics: Dictionary with demographic features
            confidence_threshold: Threshold for high confidence prediction

        Returns:
            Dictionary with prediction results and confidence assessment
        """
        predicted_class, probabilities, class_name = self.predict_single(
            time_series, demographics
        )

        max_prob = np.max(probabilities)
        is_confident = max_prob >= confidence_threshold

        # Get top 3 predictions
        top3_indices = np.argsort(probabilities)[::-1][:3]
        top3_predictions = [
            {
                'class': self.class_names[i],
                'probability': float(probabilities[i])
            }
            for i in top3_indices
        ]

        result = {
            'predicted_class': class_name,
            'predicted_class_index': int(predicted_class),
            'confidence': float(max_prob),
            'is_confident': is_confident,
            'all_probabilities': {
                self.class_names[i]: float(probabilities[i])
                for i in range(len(self.class_names))
            },
            'top3_predictions': top3_predictions
        }

        return result

    def save_preprocessor(self, save_path: str):
        """
        Save preprocessor to file

        Args:
            save_path: Path to save preprocessor
        """
        with open(save_path, 'wb') as f:
            pickle.dump(self.preprocessor, f)
        print(f"Preprocessor saved to: {save_path}")


def create_inference_pipeline(
    model_path: str,
    data_dir: str,
    preprocessor_path: str = None
) -> GaitClassifier:
    """
    Create inference pipeline with fitted preprocessor

    Args:
        model_path: Path to saved model
        data_dir: Path to training data directory
        preprocessor_path: Path to save/load preprocessor

    Returns:
        GaitClassifier instance
    """
    # Create classifier
    classifier = GaitClassifier(model_path, preprocessor_path)

    # If preprocessor not loaded, fit on training data
    if not classifier.preprocessor.is_fitted:
        print("Fitting preprocessor on training data...")
        loader = GaitDataLoader(data_dir)
        time_series, labels, demographics = loader.load_all_data()

        # Fit preprocessor
        _, _, _, _ = classifier.preprocessor.prepare_data(
            time_series, demographics, labels, fit=True
        )

        # Save fitted preprocessor
        if preprocessor_path:
            classifier.save_preprocessor(preprocessor_path)

    return classifier


if __name__ == "__main__":
    # Example usage
    model_path = "/home/lin/Workspace/aadhitya/gait_classifier/outputs/final_model.h5"
    data_dir = "/home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0"
    preprocessor_path = "/home/lin/Workspace/aadhitya/gait_classifier/outputs/preprocessor.pkl"

    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the model first using train.py")
    else:
        # Create inference pipeline
        classifier = create_inference_pipeline(
            model_path, data_dir, preprocessor_path
        )

        # Load test data
        loader = GaitDataLoader(data_dir)
        time_series, labels, demographics = loader.load_all_data()

        # Test on first sample
        print("\n" + "="*60)
        print("TESTING INFERENCE")
        print("="*60)

        test_ts = time_series[0]
        test_demo = {
            'age': demographics.iloc[0]['age'],
            'height': demographics.iloc[0]['height'],
            'weight': demographics.iloc[0]['weight'],
            'gender': demographics.iloc[0]['gender'],
            'gait_speed': demographics.iloc[0]['gait_speed'],
            'duration_severity': demographics.iloc[0]['duration_severity']
        }

        # Make prediction
        result = classifier.predict_with_confidence(test_ts, test_demo)

        print(f"\nTrue Label: {loader.get_class_names()[labels[0]]}")
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Is Confident: {result['is_confident']}")

        print("\nAll Class Probabilities:")
        for class_name, prob in result['all_probabilities'].items():
            print(f"  {class_name}: {prob:.4f}")

        print("\nTop 3 Predictions:")
        for i, pred in enumerate(result['top3_predictions'], 1):
            print(f"  {i}. {pred['class']}: {pred['probability']:.4f}")

        # Test batch prediction
        print("\n" + "="*60)
        print("TESTING BATCH INFERENCE")
        print("="*60)

        n_test = min(10, len(time_series))
        predicted_classes, probabilities = classifier.predict_batch(
            time_series[:n_test],
            demographics.iloc[:n_test]
        )

        print(f"\nPredicted {n_test} samples:")
        for i in range(n_test):
            true_class = loader.get_class_names()[labels[i]]
            pred_class = classifier.class_names[predicted_classes[i]]
            confidence = probabilities[i, predicted_classes[i]]
            print(f"  Sample {i+1}: True={true_class}, Predicted={pred_class}, Confidence={confidence:.4f}")
