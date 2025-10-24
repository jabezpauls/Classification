"""
Data Loader for Gait in Neurodegenerative Disease Database
Handles loading and parsing of PhysioNet format data files
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import re


class GaitDataLoader:
    """Load and parse gait data from PhysioNet database"""

    def __init__(self, data_dir: str):
        """
        Initialize data loader

        Args:
            data_dir: Path to gait database directory
        """
        self.data_dir = data_dir
        self.records = self._load_records()
        self.subject_info = self._load_subject_info()

    def _load_records(self) -> List[str]:
        """Load list of record names from RECORDS file"""
        records_file = os.path.join(self.data_dir, 'RECORDS')
        with open(records_file, 'r') as f:
            records = [line.strip() for line in f if line.strip()]
        return records

    def _load_subject_info(self) -> pd.DataFrame:
        """Load subject demographic and clinical information"""
        info_file = os.path.join(self.data_dir, 'subject-description.txt')

        # Read the file, skip the header row
        with open(info_file, 'r') as f:
            lines = f.readlines()[1:]  # Skip header

        data = []
        for line in lines:
            parts = line.strip().split('\t')
            if len(parts) >= 7:  # Valid data line
                subject_id = parts[0]
                group = parts[1]
                age = parts[2]
                height = parts[3]
                weight = parts[4]
                gender = parts[5]
                gait_speed = parts[6]
                duration_severity = parts[7] if len(parts) > 7 else '0'

                data.append({
                    'subject_id': subject_id,
                    'group': group,
                    'age': age,
                    'height': height,
                    'weight': weight,
                    'gender': gender,
                    'gait_speed': gait_speed,
                    'duration_severity': duration_severity
                })

        df = pd.DataFrame(data)

        # Convert to numeric, handle MISSING values
        numeric_cols = ['age', 'height', 'weight', 'gait_speed', 'duration_severity']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        return df

    def _load_time_series(self, record_name: str) -> Optional[np.ndarray]:
        """
        Load time series data from .ts file

        Args:
            record_name: Name of the record (e.g., 'als1')

        Returns:
            numpy array of shape (n_timesteps, n_features) or None if file doesn't exist
        """
        ts_file = os.path.join(self.data_dir, f'{record_name}.ts')

        if not os.path.exists(ts_file):
            return None

        try:
            data = np.loadtxt(ts_file)
            return data
        except Exception as e:
            print(f"Error loading {ts_file}: {e}")
            return None

    def get_class_label(self, record_name: str) -> int:
        """
        Get class label from record name

        Classes:
            0: Control
            1: Huntington's disease
            2: Parkinson's disease
            3: ALS (Amyotrophic Lateral Sclerosis)

        Args:
            record_name: Name of the record

        Returns:
            Class label (0-3)
        """
        if record_name.startswith('control'):
            return 0
        elif record_name.startswith('hunt'):
            return 1
        elif record_name.startswith('park'):
            return 2
        elif record_name.startswith('als'):
            return 3
        else:
            raise ValueError(f"Unknown record type: {record_name}")

    def load_all_data(self) -> Tuple[List[np.ndarray], np.ndarray, pd.DataFrame]:
        """
        Load all time series data and labels

        Returns:
            time_series: List of time series arrays (variable length)
            labels: Array of class labels
            demographics: DataFrame with demographic features
        """
        time_series = []
        labels = []
        demographics = []

        for record in self.records:
            # Load time series
            ts_data = self._load_time_series(record)
            if ts_data is not None and len(ts_data) > 0:
                time_series.append(ts_data)
                labels.append(self.get_class_label(record))

                # Get demographic info
                demo = self.subject_info[self.subject_info['subject_id'] == record]
                if not demo.empty:
                    demographics.append(demo.iloc[0])

        demographics_df = pd.DataFrame(demographics).reset_index(drop=True)

        return time_series, np.array(labels), demographics_df

    def get_class_names(self) -> List[str]:
        """Get list of class names"""
        return ['Control', 'Huntington', 'Parkinson', 'ALS']

    def get_dataset_statistics(self) -> Dict:
        """Get statistics about the dataset"""
        _, labels, demographics = self.load_all_data()

        class_names = self.get_class_names()
        unique, counts = np.unique(labels, return_counts=True)

        stats = {
            'total_subjects': len(labels),
            'class_distribution': dict(zip([class_names[i] for i in unique], counts)),
            'num_classes': len(unique),
            'age_range': (demographics['age'].min(), demographics['age'].max()),
            'gender_distribution': demographics['gender'].value_counts().to_dict(),
        }

        return stats


def print_dataset_info(data_dir: str):
    """Print information about the dataset"""
    loader = GaitDataLoader(data_dir)
    stats = loader.get_dataset_statistics()

    print("=" * 60)
    print("GAIT DATASET INFORMATION")
    print("=" * 60)
    print(f"Total Subjects: {stats['total_subjects']}")
    print(f"Number of Classes: {stats['num_classes']}")
    print(f"\nClass Distribution:")
    for class_name, count in stats['class_distribution'].items():
        print(f"  {class_name}: {count}")
    print(f"\nAge Range: {stats['age_range'][0]:.0f} - {stats['age_range'][1]:.0f} years")
    print(f"\nGender Distribution:")
    for gender, count in stats['gender_distribution'].items():
        print(f"  {gender}: {count}")
    print("=" * 60)


if __name__ == "__main__":
    # Test the data loader
    data_dir = "/home/lin/Workspace/aadhitya/gait-in-neurodegenerative-disease-database-1.0.0"
    print_dataset_info(data_dir)

    loader = GaitDataLoader(data_dir)
    time_series, labels, demographics = loader.load_all_data()

    print(f"\nLoaded {len(time_series)} time series")
    print(f"Time series shapes (first 5):")
    for i in range(min(5, len(time_series))):
        print(f"  Subject {i}: {time_series[i].shape}")
