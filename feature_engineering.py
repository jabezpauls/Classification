"""
Feature Engineering Module
Extract statistical, temporal, and frequency-domain features from gait time series
"""

import numpy as np
from scipy import stats
from scipy.signal import welch
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')


class GaitFeatureExtractor:
    """Extract features from gait time series data"""

    def __init__(self):
        self.feature_names = []

    def extract_statistical_features(self, time_series: np.ndarray) -> np.ndarray:
        """
        Extract statistical features from time series

        Args:
            time_series: Array of shape (timesteps, n_features)

        Returns:
            Statistical features
        """
        features = []

        for col in range(time_series.shape[1]):
            data = time_series[:, col]

            # Basic statistics
            features.extend([
                np.mean(data),
                np.std(data),
                np.min(data),
                np.max(data),
                np.median(data),
                np.percentile(data, 25),
                np.percentile(data, 75),
            ])

            # Advanced statistics
            features.append(stats.skew(data))
            features.append(stats.kurtosis(data))
            features.append(np.ptp(data))  # Peak-to-peak

            # Coefficient of variation
            cv = np.std(data) / (np.mean(data) + 1e-8)
            features.append(cv)

        return np.array(features)

    def extract_temporal_features(self, time_series: np.ndarray) -> np.ndarray:
        """
        Extract temporal/gait-specific features

        Args:
            time_series: Array of shape (timesteps, n_features)

        Returns:
            Temporal features
        """
        features = []

        for col in range(time_series.shape[1]):
            data = time_series[:, col]

            # Variability measures
            consecutive_diff = np.diff(data)
            features.append(np.mean(np.abs(consecutive_diff)))  # Mean absolute change
            features.append(np.std(consecutive_diff))  # Variability of changes

            # Zero crossing rate
            zero_crossings = np.sum(np.diff(np.sign(data - np.mean(data))) != 0)
            features.append(zero_crossings / len(data))

            # Autocorrelation at lag 1
            if len(data) > 1:
                autocorr = np.corrcoef(data[:-1], data[1:])[0, 1]
                features.append(autocorr if not np.isnan(autocorr) else 0)
            else:
                features.append(0)

        return np.array(features)

    def extract_frequency_features(self, time_series: np.ndarray, fs: float = 300.0) -> np.ndarray:
        """
        Extract frequency-domain features using FFT and Welch's method

        Args:
            time_series: Array of shape (timesteps, n_features)
            fs: Sampling frequency (default: 300 Hz based on .hea files)

        Returns:
            Frequency features
        """
        features = []

        for col in range(time_series.shape[1]):
            data = time_series[:, col]

            # FFT features
            fft = np.fft.fft(data)
            fft_magnitude = np.abs(fft[:len(fft)//2])
            fft_freq = np.fft.fftfreq(len(data), 1/fs)[:len(fft)//2]

            # Dominant frequency
            if len(fft_magnitude) > 0:
                dominant_freq_idx = np.argmax(fft_magnitude)
                dominant_freq = fft_freq[dominant_freq_idx]
                features.append(dominant_freq)

                # Spectral centroid
                spectral_centroid = np.sum(fft_freq * fft_magnitude) / (np.sum(fft_magnitude) + 1e-8)
                features.append(spectral_centroid)

                # Spectral spread
                spectral_spread = np.sqrt(
                    np.sum(((fft_freq - spectral_centroid) ** 2) * fft_magnitude) /
                    (np.sum(fft_magnitude) + 1e-8)
                )
                features.append(spectral_spread)

                # Spectral entropy
                psd_norm = fft_magnitude / (np.sum(fft_magnitude) + 1e-8)
                spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-8))
                features.append(spectral_entropy)
            else:
                features.extend([0, 0, 0, 0])

            # Power spectral density using Welch's method
            try:
                freqs, psd = welch(data, fs=fs, nperseg=min(256, len(data)))

                # Total power
                total_power = np.sum(psd)
                features.append(total_power)

                # Power in different frequency bands
                # Low frequency: 0-1 Hz (related to gait rhythm)
                low_freq_mask = (freqs >= 0) & (freqs < 1.0)
                low_freq_power = np.sum(psd[low_freq_mask]) / (total_power + 1e-8)
                features.append(low_freq_power)

                # Mid frequency: 1-5 Hz
                mid_freq_mask = (freqs >= 1.0) & (freqs < 5.0)
                mid_freq_power = np.sum(psd[mid_freq_mask]) / (total_power + 1e-8)
                features.append(mid_freq_power)

                # High frequency: 5+ Hz
                high_freq_mask = freqs >= 5.0
                high_freq_power = np.sum(psd[high_freq_mask]) / (total_power + 1e-8)
                features.append(high_freq_power)
            except:
                features.extend([0, 0, 0, 0])

        return np.array(features)

    def extract_gait_specific_features(self, time_series: np.ndarray) -> np.ndarray:
        """
        Extract gait-specific features based on domain knowledge

        Time series columns (13 features):
        0: Time
        1-2: L/R Stride Interval
        3-4: L/R Swing Interval
        5-6: L/R Swing (% of stride)
        7-8: L/R Stance Interval
        9-10: L/R Stance (% of stride)
        11: Double Support Interval
        12: Double Support (% of stride)

        Args:
            time_series: Array of shape (timesteps, 13)

        Returns:
            Gait-specific features
        """
        features = []

        if time_series.shape[1] >= 13:
            # Stride interval features
            l_stride = time_series[:, 1]
            r_stride = time_series[:, 2]

            # Asymmetry between left and right
            stride_asymmetry = np.mean(np.abs(l_stride - r_stride))
            features.append(stride_asymmetry)

            # Stride variability (coefficient of variation)
            stride_variability = (np.std(l_stride) + np.std(r_stride)) / (np.mean(l_stride) + np.mean(r_stride) + 1e-8)
            features.append(stride_variability)

            # Swing-stance ratio
            l_swing = time_series[:, 3]
            r_swing = time_series[:, 4]
            l_stance = time_series[:, 7]
            r_stance = time_series[:, 8]

            swing_stance_ratio = (np.mean(l_swing) + np.mean(r_swing)) / (np.mean(l_stance) + np.mean(r_stance) + 1e-8)
            features.append(swing_stance_ratio)

            # Double support features
            double_support = time_series[:, 11]
            features.append(np.mean(double_support))
            features.append(np.std(double_support))

            # Percentage features
            l_swing_pct = time_series[:, 5]
            r_swing_pct = time_series[:, 6]
            double_support_pct = time_series[:, 12]

            features.append(np.mean(l_swing_pct))
            features.append(np.mean(r_swing_pct))
            features.append(np.mean(double_support_pct))

            # Variability in percentages
            features.append(np.std(l_swing_pct))
            features.append(np.std(r_swing_pct))
            features.append(np.std(double_support_pct))

            # Gait regularity (correlation between left and right)
            stride_correlation = np.corrcoef(l_stride, r_stride)[0, 1]
            features.append(stride_correlation if not np.isnan(stride_correlation) else 0)

            swing_correlation = np.corrcoef(l_swing, r_swing)[0, 1]
            features.append(swing_correlation if not np.isnan(swing_correlation) else 0)

        return np.array(features)

    def extract_all_features(self, time_series: np.ndarray) -> np.ndarray:
        """
        Extract all features from time series

        Args:
            time_series: Array of shape (timesteps, n_features)

        Returns:
            Combined feature vector
        """
        features = []

        # Extract all feature types
        stat_features = self.extract_statistical_features(time_series)
        temporal_features = self.extract_temporal_features(time_series)
        freq_features = self.extract_frequency_features(time_series)
        gait_features = self.extract_gait_specific_features(time_series)

        # Combine all features
        features = np.concatenate([
            stat_features,
            temporal_features,
            freq_features,
            gait_features
        ])

        return features

    def extract_features_batch(self, time_series_list: List[np.ndarray]) -> np.ndarray:
        """
        Extract features from a batch of time series

        Args:
            time_series_list: List of time series arrays

        Returns:
            Feature matrix of shape (n_samples, n_features)
        """
        feature_list = []

        for ts in time_series_list:
            features = self.extract_all_features(ts)
            feature_list.append(features)

        return np.array(feature_list)

    def get_feature_importance_names(self, n_features_per_column: int = 13) -> List[str]:
        """
        Get descriptive names for extracted features

        Args:
            n_features_per_column: Number of features in time series

        Returns:
            List of feature names
        """
        names = []

        # Statistical features
        stat_names = ['mean', 'std', 'min', 'max', 'median', 'q25', 'q75',
                      'skew', 'kurtosis', 'range', 'cv']
        for i in range(n_features_per_column):
            for stat in stat_names:
                names.append(f'col{i}_{stat}')

        # Temporal features
        temporal_names = ['mean_abs_change', 'std_change', 'zero_crossing_rate', 'autocorr']
        for i in range(n_features_per_column):
            for temp in temporal_names:
                names.append(f'col{i}_{temp}')

        # Frequency features
        freq_names = ['dominant_freq', 'spectral_centroid', 'spectral_spread',
                      'spectral_entropy', 'total_power', 'low_freq_power',
                      'mid_freq_power', 'high_freq_power']
        for i in range(n_features_per_column):
            for freq in freq_names:
                names.append(f'col{i}_{freq}')

        # Gait-specific features
        gait_names = [
            'stride_asymmetry', 'stride_variability', 'swing_stance_ratio',
            'double_support_mean', 'double_support_std',
            'l_swing_pct_mean', 'r_swing_pct_mean', 'double_support_pct_mean',
            'l_swing_pct_std', 'r_swing_pct_std', 'double_support_pct_std',
            'stride_correlation', 'swing_correlation'
        ]
        names.extend(gait_names)

        return names


if __name__ == "__main__":
    # Test feature extraction
    from data_loader import GaitDataLoader

    data_dir = "/home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0"
    loader = GaitDataLoader(data_dir)
    time_series, labels, demographics = loader.load_all_data()

    print("Testing feature extraction...")
    extractor = GaitFeatureExtractor()

    # Extract features from first sample
    sample_ts = time_series[0]
    features = extractor.extract_all_features(sample_ts)

    print(f"Time series shape: {sample_ts.shape}")
    print(f"Extracted features shape: {features.shape}")
    print(f"Number of features: {len(features)}")

    # Extract features from all samples
    all_features = extractor.extract_features_batch(time_series[:5])
    print(f"\nBatch feature extraction shape: {all_features.shape}")

    # Show feature statistics
    print(f"\nFeature statistics:")
    print(f"  Mean: {np.mean(features):.4f}")
    print(f"  Std: {np.std(features):.4f}")
    print(f"  Min: {np.min(features):.4f}")
    print(f"  Max: {np.max(features):.4f}")
