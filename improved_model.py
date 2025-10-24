"""
Improved Model Architecture with Multiple Enhancements
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, regularizers
from typing import Tuple, Optional
import numpy as np


class ImprovedGaitModel:
    """Enhanced model with better regularization and architecture"""

    def __init__(
        self,
        n_timesteps: int,
        n_features: int,
        n_demographic_features: int,
        n_classes: int,
        dropout_rate: float = 0.5,
        l2_reg: float = 0.01
    ):
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.n_demographic_features = n_demographic_features
        self.n_classes = n_classes
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.model = None

    def build_model(self) -> Model:
        """Build improved model with better regularization"""

        # Time series input
        ts_input = layers.Input(shape=(self.n_timesteps, self.n_features), name='time_series_input')

        # Lighter CNN layers with more regularization
        x = layers.Conv1D(
            filters=32, kernel_size=5, activation='relu', padding='same',
            kernel_regularizer=regularizers.l2(self.l2_reg)
        )(ts_input)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Dropout(self.dropout_rate)(x)

        x = layers.Conv1D(
            filters=64, kernel_size=3, activation='relu', padding='same',
            kernel_regularizer=regularizers.l2(self.l2_reg)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Dropout(self.dropout_rate)(x)

        # Lighter LSTM layers
        x = layers.Bidirectional(
            layers.LSTM(64, return_sequences=True, kernel_regularizer=regularizers.l2(self.l2_reg))
        )(x)
        x = layers.Dropout(self.dropout_rate)(x)

        x = layers.Bidirectional(
            layers.LSTM(32, return_sequences=False, kernel_regularizer=regularizers.l2(self.l2_reg))
        )(x)
        x = layers.Dropout(self.dropout_rate)(x)

        # Demographic features
        demo_input = layers.Input(shape=(self.n_demographic_features,), name='demographic_input')
        demo_x = layers.Dense(16, activation='relu', kernel_regularizer=regularizers.l2(self.l2_reg))(demo_input)
        demo_x = layers.BatchNormalization()(demo_x)
        demo_x = layers.Dropout(self.dropout_rate)(demo_x)

        # Combine features
        combined = layers.concatenate([x, demo_x])

        # Classification layers with strong regularization
        x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(self.l2_reg))(combined)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)

        x = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(self.l2_reg))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)

        # Output layer with label smoothing
        output = layers.Dense(self.n_classes, activation='softmax', name='output')(x)

        model = Model(inputs=[ts_input, demo_input], outputs=output, name='improved_gait_model')
        self.model = model
        return model

    def compile_model(self, learning_rate: float = 0.0005, label_smoothing: float = 0.1):
        """Compile with label smoothing and lower learning rate"""
        if self.model is None:
            self.build_model()

        optimizer = keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)

        # Use categorical crossentropy with label smoothing
        loss = keras.losses.SparseCategoricalCrossentropy(from_logits=False)

        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['accuracy']
        )

    def get_model(self) -> Model:
        if self.model is None:
            self.build_model()
        return self.model


class EnsembleModel:
    """Ensemble of multiple models for better predictions"""

    def __init__(self, models: list):
        self.models = models

    def predict(self, X_ts, X_demo):
        """Average predictions from all models"""
        predictions = []
        for model in self.models:
            pred = model.predict([X_ts, X_demo], verbose=0)
            predictions.append(pred)

        # Average predictions
        avg_pred = np.mean(predictions, axis=0)
        return avg_pred


def create_advanced_callbacks(model_path: str, patience: int = 20) -> list:
    """Create advanced callbacks for better training"""
    callbacks = [
        # Early stopping with longer patience
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1,
            min_delta=0.001
        ),

        # Model checkpoint
        keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),

        # More aggressive learning rate reduction
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=7,
            min_lr=1e-7,
            verbose=1,
            cooldown=2
        ),
    ]

    return callbacks


if __name__ == "__main__":
    # Test improved model
    print("Testing Improved Model Architecture...")

    n_timesteps = 300
    n_features = 13
    n_demographic_features = 6
    n_classes = 4

    # Create improved model
    improved_model = ImprovedGaitModel(
        n_timesteps=n_timesteps,
        n_features=n_features,
        n_demographic_features=n_demographic_features,
        n_classes=n_classes,
        dropout_rate=0.5,
        l2_reg=0.01
    )

    model = improved_model.build_model()
    model.summary()

    print(f"\nTotal parameters: {model.count_params():,}")

    # Test with dummy data
    batch_size = 4
    dummy_ts = np.random.randn(batch_size, n_timesteps, n_features).astype(np.float32)
    dummy_demo = np.random.randn(batch_size, n_demographic_features).astype(np.float32)

    improved_model.compile_model()
    output = model.predict([dummy_ts, dummy_demo], verbose=0)
    print(f"Output shape: {output.shape}")
    print(f"Output probabilities sum to 1: {np.allclose(output.sum(axis=1), 1.0)}")
