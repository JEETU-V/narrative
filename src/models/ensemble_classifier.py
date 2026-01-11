# src/models/ensemble_classifier.py
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Any
from sklearn.ensemble import VotingClassifier, StackingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

class NeuralEnsemble(nn.Module):
    """Neural network ensemble component"""
    def __init__(self, config=None, input_dim: int = 100, num_classes: int = 2):
        """Accept either a config dict or explicit input_dim/num_classes for compatibility."""
        super().__init__()
        # Allow old code to pass a dict config or keyword args
        if isinstance(config, dict):
            input_dim = config.get("input_dim", input_dim)
            num_classes = config.get("num_classes", num_classes)
        elif config is not None and not isinstance(config, dict):
            # If legacy code passed something unexpected, ignore and use defaults
            pass

        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)

        self.fc = nn.Sequential(
            nn.Linear(self.input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, self.num_classes)
        )
    
    def forward(self, x):
        return self.fc(torch.tensor(x, dtype=torch.float32))

class EnsembleConsistencyClassifier:
    """Ensemble classifier combining multiple strategies"""
    
    def __init__(self, config):
        self.config = config
        
        # Base classifiers
        self.classifiers = {
            'xgboost': xgb.XGBClassifier(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            ),
            'lightgbm': lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            ),
            'catboost': CatBoostClassifier(
                iterations=200,
                depth=7,
                learning_rate=0.05,
                random_seed=42,
                verbose=False
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        }
        
        # Neural network ensemble
        self.neural_ensemble = NeuralEnsemble(config)
        
        # Meta-classifier
        self.meta_classifier = self._create_meta_classifier()
        
        # Feature importance tracker
        self.feature_importance = {}
        
        # Calibration models
        self.calibrated_classifiers = {}
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Fit ensemble with multiple strategies"""
        
        # Feature engineering
        X_train_enhanced = self._enhance_features(X_train)
        
        # Train base classifiers
        for name, clf in self.classifiers.items():
            print(f"Training {name}...")
            
            # Train with calibration if validation data available
            if X_val is not None and y_val is not None:
                calibrated_clf = CalibratedClassifierCV(clf, method='sigmoid', cv='prefit')
                clf.fit(X_train_enhanced, y_train)
                calibrated_clf.fit(X_val, y_val)
                self.calibrated_classifiers[name] = calibrated_clf
            else:
                clf.fit(X_train_enhanced, y_train)
            
            # Store feature importance
            if hasattr(clf, 'feature_importances_'):
                self.feature_importance[name] = clf.feature_importances_
        
        # Train neural ensemble
        self.neural_ensemble.fit(X_train, y_train, X_val, y_val)
        
        # Generate meta-features
        meta_features = self._generate_meta_features(X_train_enhanced)
        
        # Train meta-classifier
        self.meta_classifier.fit(meta_features, y_train)
        
        # Ensemble calibration
        self._calibrate_ensemble(X_train_enhanced, y_train)
    
    def predict(self, X):
        """Predict with ensemble"""
        
        # Generate predictions from all classifiers
        all_predictions = []
        all_probabilities = []
        
        # Base classifiers
        X_enhanced = self._enhance_features(X)
        
        for name, clf in self.classifiers.items():
            if name in self.calibrated_classifiers:
                proba = self.calibrated_classifiers[name].predict_proba(X_enhanced)
            else:
                proba = clf.predict_proba(X_enhanced)
            
            all_probabilities.append(proba)
            all_predictions.append(proba.argmax(axis=1))
        
        # Neural ensemble
        neural_pred, neural_proba = self.neural_ensemble.predict(X)
        all_probabilities.append(neural_proba)
        all_predictions.append(neural_pred)
        
        # Generate meta-features
        meta_features = self._generate_meta_features(X_enhanced)
        
        # Meta-classifier prediction
        meta_pred = self.meta_classifier.predict(meta_features)
        meta_proba = self.meta_classifier.predict_proba(meta_features)
        
        # Combine predictions
        final_prediction = self._combine_predictions(
            all_predictions, all_probabilities, meta_pred, meta_proba
        )
        
        # Confidence calibration
        final_confidence = self._calibrate_confidence(
            all_probabilities, meta_proba, final_prediction
        )
        
        return final_prediction, final_confidence
    
    def _enhance_features(self, X):
        """Enhance features with domain-specific transformations"""
        
        enhanced = X.copy()
        
        # Add interaction features
        n_features = X.shape[1]
        for i in range(n_features):
            for j in range(i+1, min(i+3, n_features)):  # Limit interactions
                enhanced = np.hstack([
                    enhanced,
                    (X[:, i] * X[:, j]).reshape(-1, 1),  # Multiplicative
                    (X[:, i] + X[:, j]).reshape(-1, 1),  # Additive
                    np.abs(X[:, i] - X[:, j]).reshape(-1, 1)  # Difference
                ])
        
        # Add polynomial features (2nd degree)
        for i in range(min(10, n_features)):  # Limit to first 10 features
            enhanced = np.hstack([
                enhanced,
                (X[:, i] ** 2).reshape(-1, 1),
                np.sqrt(np.abs(X[:, i])).reshape(-1, 1)
            ])
        
        # Add statistical features
        enhanced = np.hstack([
            enhanced,
            X.mean(axis=1, keepdims=True),
            X.std(axis=1, keepdims=True),
            X.max(axis=1, keepdims=True),
            X.min(axis=1, keepdims=True)
        ])
        
        return enhanced
    
    def _generate_meta_features(self, X):
        """Generate meta-features from base classifier predictions"""
        
        meta_features = []
        
        # Base classifier predictions
        for name, clf in self.classifiers.items():
            if name in self.calibrated_classifiers:
                proba = self.calibrated_classifiers[name].predict_proba(X)
            else:
                proba = clf.predict_proba(X)
            
            meta_features.extend([
                proba[:, 0],  # Probability of class 0
                proba[:, 1],  # Probability of class 1
                proba[:, 1] - proba[:, 0],  # Margin
                np.max(proba, axis=1),  # Maximum confidence
                np.std(proba, axis=1)  # Uncertainty
            ])
        
        # Neural ensemble predictions
        neural_pred, neural_proba = self.neural_ensemble.predict(X)
        meta_features.extend([
            neural_proba[:, 0],
            neural_proba[:, 1],
            neural_proba[:, 1] - neural_proba[:, 0],
            np.max(neural_proba, axis=1),
            np.std(neural_proba, axis=1)
        ])
        
        # Original features (selected)
        feature_importance_combined = np.mean(list(self.feature_importance.values()), axis=0)
        top_features = np.argsort(feature_importance_combined)[-10:]  # Top 10 features
        meta_features.append(X[:, top_features])
        
        return np.column_stack(meta_features)
    
    def _combine_predictions(self, all_predictions, all_probabilities, 
                            meta_pred, meta_proba):
        """Combine predictions using multiple strategies"""
        
        # Strategy 1: Weighted voting based on validation performance
        weights = self._calculate_classifier_weights(all_probabilities)
        weighted_votes = np.zeros_like(all_predictions[0], dtype=float)
        
        for i, pred in enumerate(all_predictions):
            weighted_votes += pred * weights[i]
        
        # Strategy 2: Stacking with meta-classifier
        stacked_pred = meta_pred
        
        # Strategy 3: Bayesian model averaging
        bma_pred = self._bayesian_model_averaging(all_probabilities)
        
        # Final combination (ensemble of ensembles)
        final_pred = np.round(
            (weighted_votes + stacked_pred + bma_pred) / 3
        ).astype(int)
        
        return final_pred
    
    def _calculate_classifier_weights(self, all_probabilities):
        """Calculate classifier weights based on confidence consistency"""
        
        n_classifiers = len(all_probabilities)
        weights = np.ones(n_classifiers) / n_classifiers
        
        # Adjust weights based on confidence patterns
        for i, proba in enumerate(all_probabilities):
            # Reward classifiers with clear decisions (high confidence when correct)
            confidence = np.max(proba, axis=1)
            uncertainty = 1 - confidence
            
            # Lower weight for highly uncertain predictions
            if np.mean(uncertainty) > 0.3:
                weights[i] *= 0.8
            
            # Reward consistent probability distributions
            proba_std = np.std(proba, axis=1)
            if np.mean(proba_std) < 0.1:  # Too uniform
                weights[i] *= 0.9
        
        # Normalize weights
        weights = weights / weights.sum()
        
        return weights
    
    def _bayesian_model_averaging(self, all_probabilities):
        """Bayesian Model Averaging for probability combination"""
        
        # Assume equal prior for each classifier
        n_classifiers = len(all_probabilities)
        prior = 1.0 / n_classifiers
        
        # Combine probabilities
        combined_proba = np.zeros_like(all_probabilities[0])
        
        for proba in all_probabilities:
            combined_proba += proba * prior
        
        # Predict class with highest combined probability
        return combined_proba.argmax(axis=1)
    
    def _calibrate_confidence(self, all_probabilities, meta_proba, final_prediction):
        """Calibrate confidence scores"""
        
        # Combine probabilities from all sources
        combined_proba = np.mean(all_probabilities + [meta_proba], axis=0)
        
        # Adjust based on agreement
        agreement = self._calculate_agreement(all_probabilities, meta_proba)
        
        # Confidence is combination of probability and agreement
        confidence = (
            0.7 * combined_proba[np.arange(len(final_prediction)), final_prediction] +
            0.3 * agreement
        )
        
        return confidence
    
    def _calculate_agreement(self, all_probabilities, meta_proba):
        """Calculate agreement between classifiers"""
        
        all_proba = all_probabilities + [meta_proba]
        n_classifiers = len(all_proba)
        
        # Calculate pairwise agreement
        agreements = []
        for i in range(n_classifiers):
            for j in range(i+1, n_classifiers):
                # Agreement on predicted class
                pred_i = all_proba[i].argmax(axis=1)
                pred_j = all_proba[j].argmax(axis=1)
                agreement_ij = (pred_i == pred_j).astype(float)
                agreements.append(agreement_ij)
        
        # Average agreement
        if agreements:
            agreement = np.mean(agreements, axis=0)
        else:
            agreement = np.ones(len(all_proba[0]))
        
        return agreement