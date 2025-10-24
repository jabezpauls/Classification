"""
Deep Learning Models for Gait Classification
Hybrid CNN-LSTM architecture with attention mechanism
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from typing import Tuple, Optional
import numpy as np


class AttentionLayer(layers.Layer):
    """Attention mechanism for sequence data"""

    def __init__(self, units: int, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(self.units,),
            initializer='zeros',
            trainable=True
        )
        self.u = self.add_weight(
            name='attention_context',
            shape=(self.units,),
            initializer='glorot_uniform',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs, mask=None):
        # inputs shape: (batch_size, time_steps, features)
        # Compute attention scores
        score = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        attention_weights = tf.nn.softmax(tf.tensordot(score, self.u, axes=1), axis=1)

        # Apply attention weights
        attention_weights = tf.expand_dims(attention_weights, -1)
        weighted_input = inputs * attention_weights
        output = tf.reduce_sum(weighted_input, axis=1)

        return output

    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({'units': self.units})
        return config


class GaitCNNLSTMModel:
    """Hybrid CNN-LSTM model for gait classification"""

    def __init__(
        self,
        n_timesteps: int,
        n_features: int,
        n_demographic_features: int,
        n_classes: int,
        use_attention: bool = True
    ):
        """
        Initialize the model

        Args:
            n_timesteps: Maximum number of time steps
            n_features: Number of features in time series
            n_demographic_features: Number of demographic features
            n_classes: Number of output classes
            use_attention: Whether to use attention mechanism
        """
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.n_demographic_features = n_demographic_features
        self.n_classes = n_classes
        self.use_attention = use_attention
        self.model = None

    def build_model(self) -> Model:
        """Build the hybrid CNN-LSTM model"""

        # Time series input
        ts_input = layers.Input(shape=(self.n_timesteps, self.n_features), name='time_series_input')

        # CNN layers for feature extraction
        x = layers.Conv1D(filters=64, kernel_size=5, activation='relu', padding='same')(ts_input)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Dropout(0.3)(x)

        x = layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Dropout(0.3)(x)

        # LSTM layers for temporal modeling
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
        x = layers.Dropout(0.4)(x)

        x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
        x = layers.Dropout(0.4)(x)

        # Attention or Global pooling
        if self.use_attention:
            ts_features = AttentionLayer(units=64)(x)
        else:
            ts_features = layers.GlobalAveragePooling1D()(x)

        # Demographic features input
        demo_input = layers.Input(shape=(self.n_demographic_features,), name='demographic_input')

        # Process demographic features
        demo_x = layers.Dense(32, activation='relu')(demo_input)
        demo_x = layers.BatchNormalization()(demo_x)
        demo_x = layers.Dropout(0.3)(demo_x)

        demo_x = layers.Dense(16, activation='relu')(demo_x)
        demo_x = layers.BatchNormalization()(demo_x)

        # Combine time series and demographic features
        combined = layers.concatenate([ts_features, demo_x])

        # Final classification layers
        x = layers.Dense(128, activation='relu')(combined)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)

        x = layers.Dense(64, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)

        # Output layer
        output = layers.Dense(self.n_classes, activation='softmax', name='output')(x)

        # Create model
        model = Model(inputs=[ts_input, demo_input], outputs=output, name='gait_cnn_lstm_model')

        self.model = model
        return model

    def compile_model(
        self,
        learning_rate: float = 0.001,
        class_weights: Optional[dict] = None
    ):
        """
        Compile the model

        Args:
            learning_rate: Learning rate for optimizer
            class_weights: Class weights for handling imbalanced data
        """
        if self.model is None:
            self.build_model()

        # Use Adam optimizer with learning rate scheduling
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

        # Compile with appropriate loss and metrics
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def get_model(self) -> Model:
        """Get the compiled model"""
        if self.model is None:
            self.build_model()
        return self.model


class SimpleLSTMModel:
    """Simple LSTM model for comparison"""

    def __init__(
        self,
        n_timesteps: int,
        n_features: int,
        n_demographic_features: int,
        n_classes: int
    ):
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.n_demographic_features = n_demographic_features
        self.n_classes = n_classes
        self.model = None

    def build_model(self) -> Model:
        """Build simple LSTM model"""

        # Time series input
        ts_input = layers.Input(shape=(self.n_timesteps, self.n_features), name='time_series_input')

        # LSTM layers
        x = layers.LSTM(128, return_sequences=True)(ts_input)
        x = layers.Dropout(0.4)(x)
        x = layers.LSTM(64)(x)
        x = layers.Dropout(0.4)(x)

        # Demographic input
        demo_input = layers.Input(shape=(self.n_demographic_features,), name='demographic_input')
        demo_x = layers.Dense(16, activation='relu')(demo_input)

        # Combine
        combined = layers.concatenate([x, demo_x])

        # Classification
        x = layers.Dense(64, activation='relu')(combined)
        x = layers.Dropout(0.5)(x)
        output = layers.Dense(self.n_classes, activation='softmax')(x)

        model = Model(inputs=[ts_input, demo_input], outputs=output, name='simple_lstm_model')
        self.model = model
        return model

    def compile_model(self, learning_rate: float = 0.001):
        """Compile the model"""
        if self.model is None:
            self.build_model()

        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def get_model(self) -> Model:
        """Get the compiled model"""
        if self.model is None:
            self.build_model()
        return self.model


class Simple1DCNNModel:
    """Simple 1D CNN model for comparison"""

    def __init__(
        self,
        n_timesteps: int,
        n_features: int,
        n_demographic_features: int,
        n_classes: int
    ):
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.n_demographic_features = n_demographic_features
        self.n_classes = n_classes
        self.model = None

    def build_model(self) -> Model:
        """Build simple 1D CNN model"""

        # Time series input
        ts_input = layers.Input(shape=(self.n_timesteps, self.n_features), name='time_series_input')

        # CNN layers
        x = layers.Conv1D(filters=64, kernel_size=5, activation='relu', padding='same')(ts_input)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Dropout(0.3)(x)

        x = layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same')(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Dropout(0.3)(x)

        x = layers.GlobalAveragePooling1D()(x)

        # Demographic input
        demo_input = layers.Input(shape=(self.n_demographic_features,), name='demographic_input')
        demo_x = layers.Dense(16, activation='relu')(demo_input)

        # Combine
        combined = layers.concatenate([x, demo_x])

        # Classification
        x = layers.Dense(64, activation='relu')(combined)
        x = layers.Dropout(0.5)(x)
        output = layers.Dense(self.n_classes, activation='softmax')(x)

        model = Model(inputs=[ts_input, demo_input], outputs=output, name='simple_cnn_model')
        self.model = model
        return model

    def compile_model(self, learning_rate: float = 0.001):
        """Compile the model"""
        if self.model is None:
            self.build_model()

        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def get_model(self) -> Model:
        """Get the compiled model"""
        if self.model is None:
            self.build_model()
        return self.model


def create_callbacks(model_path: str, patience: int = 15) -> list:
    """
    Create training callbacks

    Args:
        model_path: Path to save best model
        patience: Patience for early stopping

    Returns:
        List of callbacks
    """
    callbacks = [
        # Early stopping
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),

        # Model checkpoint
        keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),

        # Reduce learning rate on plateau
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),

        # TensorBoard logging (optional)
        # keras.callbacks.TensorBoard(log_dir='./logs')
    ]

    return callbacks


if __name__ == "__main__":
    # Test model creation
    print("Testing model architectures...")

    n_timesteps = 300
    n_features = 13
    n_demographic_features = 6
    n_classes = 4

    # Test CNN-LSTM model
    print("\n1. CNN-LSTM Model with Attention:")
    cnn_lstm = GaitCNNLSTMModel(
        n_timesteps=n_timesteps,
        n_features=n_features,
        n_demographic_features=n_demographic_features,
        n_classes=n_classes,
        use_attention=True
    )
    model = cnn_lstm.build_model()
    model.summary()

    print(f"\nTotal parameters: {model.count_params():,}")

    # Test with dummy data
    batch_size = 4
    dummy_ts = np.random.randn(batch_size, n_timesteps, n_features).astype(np.float32)
    dummy_demo = np.random.randn(batch_size, n_demographic_features).astype(np.float32)

    output = model.predict([dummy_ts, dummy_demo], verbose=0)
    print(f"Output shape: {output.shape}")
    print(f"Output probabilities sum to 1: {np.allclose(output.sum(axis=1), 1.0)}")
