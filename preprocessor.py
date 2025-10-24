"""
Data Preprocessing Module
Handles cleaning, normalization, and preparation of gait data
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer


class GaitPreprocessor:
    """Preprocess gait data for model training"""

    def __init__(self):
        self.demographic_scaler = StandardScaler()
        self.time_series_scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.demographic_imputer = SimpleImputer(strategy='median')
        self.is_fitted = False

    def prepare_demographics(
        self,
        demographics: pd.DataFrame,
        fit: bool = True
    ) -> np.ndarray:
        """
        Prepare demographic features

        Args:
            demographics: DataFrame with demographic information
            fit: Whether to fit the scaler and imputer

        Returns:
            Processed demographic features
        """
        # Select numeric features
        numeric_features = ['age', 'height', 'weight', 'gait_speed', 'duration_severity']
        demo_numeric = demographics[numeric_features].values

        # Handle missing values
        if fit:
            demo_numeric = self.demographic_imputer.fit_transform(demo_numeric)
        else:
            demo_numeric = self.demographic_imputer.transform(demo_numeric)

        # Encode gender (f=0, m=1)
        gender_encoded = (demographics['gender'] == 'm').astype(int).values.reshape(-1, 1)

        # Combine numeric features with gender
        demo_features = np.hstack([demo_numeric, gender_encoded])

        # Standardize
        if fit:
            demo_features = self.demographic_scaler.fit_transform(demo_features)
        else:
            demo_features = self.demographic_scaler.transform(demo_features)

        return demo_features

    def pad_time_series(
        self,
        time_series: List[np.ndarray],
        max_length: Optional[int] = None,
        padding_value: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pad time series to uniform length

        Args:
            time_series: List of time series arrays with shape (timesteps, features)
            max_length: Maximum sequence length. If None, use the longest sequence
            padding_value: Value to use for padding

        Returns:
            padded_sequences: Array of shape (n_samples, max_length, n_features)
            sequence_lengths: Original length of each sequence
        """
        if max_length is None:
            max_length = max(ts.shape[0] for ts in time_series)

        n_features = time_series[0].shape[1]
        n_samples = len(time_series)

        padded = np.full((n_samples, max_length, n_features), padding_value, dtype=np.float32)
        lengths = np.zeros(n_samples, dtype=np.int32)

        for i, ts in enumerate(time_series):
            length = min(ts.shape[0], max_length)
            padded[i, :length, :] = ts[:length]
            lengths[i] = length

        return padded, lengths

    def normalize_time_series(
        self,
        time_series: List[np.ndarray],
        fit: bool = True
    ) -> List[np.ndarray]:
        """
        Normalize time series data

        Args:
            time_series: List of time series arrays
            fit: Whether to fit the scaler

        Returns:
            Normalized time series
        """
        # Flatten all time series for fitting
        if fit:
            all_data = np.vstack(time_series)
            self.time_series_scaler.fit(all_data)

        # Normalize each time series
        normalized = []
        for ts in time_series:
            normalized.append(self.time_series_scaler.transform(ts))

        return normalized

    def prepare_data(
        self,
        time_series: List[np.ndarray],
        demographics: pd.DataFrame,
        labels: np.ndarray,
        max_length: Optional[int] = None,
        fit: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare all data for training

        Args:
            time_series: List of time series arrays
            demographics: DataFrame with demographic information
            labels: Array of class labels
            max_length: Maximum sequence length for padding
            fit: Whether to fit scalers and encoders

        Returns:
            padded_ts: Padded and normalized time series
            seq_lengths: Original sequence lengths
            demo_features: Processed demographic features
            encoded_labels: Encoded labels
        """
        # Normalize time series
        normalized_ts = self.normalize_time_series(time_series, fit=fit)

        # Pad time series
        padded_ts, seq_lengths = self.pad_time_series(normalized_ts, max_length=max_length)

        # Prepare demographic features
        demo_features = self.prepare_demographics(demographics, fit=fit)

        # Encode labels
        if fit:
            encoded_labels = self.label_encoder.fit_transform(labels)
        else:
            encoded_labels = self.label_encoder.transform(labels)

        if fit:
            self.is_fitted = True

        return padded_ts, seq_lengths, demo_features, encoded_labels

    def get_feature_names(self) -> List[str]:
        """Get names of demographic features"""
        return ['age', 'height', 'weight', 'gait_speed', 'duration_severity', 'gender']

    def get_class_names(self) -> List[str]:
        """Get class names"""
        if self.is_fitted:
            return list(self.label_encoder.classes_)
        return []


class DataAugmentation:
    """Data augmentation techniques for time series"""

    @staticmethod
    def jitter(time_series: np.ndarray, sigma: float = 0.03) -> np.ndarray:
        """
        Add random noise to time series

        Args:
            time_series: Time series array of shape (timesteps, features)
            sigma: Standard deviation of noise

        Returns:
            Augmented time series
        """
        noise = np.random.normal(0, sigma, time_series.shape)
        return time_series + noise

    @staticmethod
    def scaling(time_series: np.ndarray, sigma: float = 0.1) -> np.ndarray:
        """
        Scale time series by random factor

        Args:
            time_series: Time series array of shape (timesteps, features)
            sigma: Standard deviation of scaling factor

        Returns:
            Augmented time series
        """
        scaling_factor = np.random.normal(1.0, sigma, (1, time_series.shape[1]))
        return time_series * scaling_factor

    @staticmethod
    def time_warp(time_series: np.ndarray, sigma: float = 0.2) -> np.ndarray:
        """
        Randomly warp time series in time dimension

        Args:
            time_series: Time series array of shape (timesteps, features)
            sigma: Strength of warping

        Returns:
            Augmented time series
        """
        from scipy.interpolate import CubicSpline

        timesteps = time_series.shape[0]
        orig_steps = np.arange(timesteps)

        # Random smooth warping curve
        warp_steps = np.linspace(0, timesteps - 1, num=5)
        random_warps = np.random.normal(0, sigma * timesteps, size=5)
        warp = np.cumsum(random_warps)
        warp = (warp - warp[0]) / (warp[-1] - warp[0]) * (timesteps - 1)

        # Interpolate warping
        warper = CubicSpline(warp_steps, warp)
        warped_steps = warper(orig_steps)
        warped_steps = np.clip(warped_steps, 0, timesteps - 1)

        # Apply warping to each feature
        warped = np.zeros_like(time_series)
        for i in range(time_series.shape[1]):
            interpolator = CubicSpline(orig_steps, time_series[:, i])
            warped[:, i] = interpolator(warped_steps)

        return warped

    @staticmethod
    def window_slice(time_series: np.ndarray, reduce_ratio: float = 0.9) -> np.ndarray:
        """
        Extract a random slice from time series and interpolate to original length

        Args:
            time_series: Time series array of shape (timesteps, features)
            reduce_ratio: Ratio of original length to keep

        Returns:
            Augmented time series
        """
        from scipy.interpolate import CubicSpline

        timesteps = time_series.shape[0]
        target_len = int(timesteps * reduce_ratio)

        if target_len < 2:
            return time_series

        # Random start position
        start = np.random.randint(0, timesteps - target_len)
        end = start + target_len

        # Extract slice
        sliced = time_series[start:end]

        # Interpolate back to original length
        orig_steps = np.arange(target_len)
        new_steps = np.linspace(0, target_len - 1, timesteps)

        augmented = np.zeros_like(time_series)
        for i in range(time_series.shape[1]):
            interpolator = CubicSpline(orig_steps, sliced[:, i])
            augmented[:, i] = interpolator(new_steps)

        return augmented

    def augment(
        self,
        time_series: np.ndarray,
        methods: List[str] = ['jitter', 'scaling'],
        **kwargs
    ) -> np.ndarray:
        """
        Apply multiple augmentation methods

        Args:
            time_series: Time series array
            methods: List of augmentation methods to apply
            **kwargs: Arguments for specific augmentation methods

        Returns:
            Augmented time series
        """
        augmented = time_series.copy()

        for method in methods:
            if method == 'jitter':
                augmented = self.jitter(augmented, **kwargs.get('jitter_params', {}))
            elif method == 'scaling':
                augmented = self.scaling(augmented, **kwargs.get('scaling_params', {}))
            elif method == 'time_warp':
                augmented = self.time_warp(augmented, **kwargs.get('warp_params', {}))
            elif method == 'window_slice':
                augmented = self.window_slice(augmented, **kwargs.get('slice_params', {}))

        return augmented


if __name__ == "__main__":
    # Test preprocessing
    from data_loader import GaitDataLoader

    data_dir = "/home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0"
    loader = GaitDataLoader(data_dir)
    time_series, labels, demographics = loader.load_all_data()

    print("Testing preprocessing...")
    preprocessor = GaitPreprocessor()
    padded_ts, seq_lengths, demo_features, encoded_labels = preprocessor.prepare_data(
        time_series, demographics, labels, fit=True
    )

    print(f"Padded time series shape: {padded_ts.shape}")
    print(f"Sequence lengths shape: {seq_lengths.shape}")
    print(f"Demographic features shape: {demo_features.shape}")
    print(f"Encoded labels shape: {encoded_labels.shape}")
    print(f"Unique labels: {np.unique(encoded_labels)}")

    # Test augmentation
    print("\nTesting data augmentation...")
    augmenter = DataAugmentation()
    original = time_series[0]
    augmented = augmenter.augment(original, methods=['jitter', 'scaling'])
    print(f"Original shape: {original.shape}")
    print(f"Augmented shape: {augmented.shape}")
    print(f"Mean difference: {np.mean(np.abs(augmented - original)):.4f}")
