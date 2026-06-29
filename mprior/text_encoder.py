"""
Transformer text-encoding utilities
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Union, List
import torch
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

from .config import get_config


class TransformerTextEncoder:
    """Transformer text encoder"""

    def __init__(self, encoder_name: str = 'bge_base', config=None, cache_dir: str = None):
        self.config = config if config is not None else get_config()
        self.encoder_name = encoder_name

        encoder_config = self.config.get_encoder_config(encoder_name)
        self.model_name = encoder_config['model_name']
        self.embedding_dim = encoder_config['dim']
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        if cache_dir is None:
            cache_dir = str(self.config.model_cache_dir)

        self.model_cache_dir = Path(cache_dir)
        self.model = None
        self.cache_dir = self.config.embeddings_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _load_model(self):
        if self.model is None:
            self.model = SentenceTransformer(
                self.model_name,
                cache_folder=str(self.model_cache_dir),
                device=self.device
            )

    def encode(self, texts: Union[List[str], pd.Series], batch_size: int = 32,
               show_progress: bool = True) -> np.ndarray:
        self._load_model()

        if isinstance(texts, pd.Series):
            texts = texts.tolist()

        texts = [str(t).strip() if pd.notna(t) else "" for t in texts]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=False
        )
        return embeddings

    def get_embeddings(self, hospital: str, texts: Union[List[str], pd.Series],
                       force_recompute: bool = False) -> np.ndarray:
        cache_file = self.cache_dir / f'{self.encoder_name}_{hospital}.npy'
        if cache_file.exists() and not force_recompute:
            return np.load(cache_file)
        return self.encode_and_cache(hospital, texts, force_recompute=force_recompute)

    def encode_and_cache(self, hospital: str, texts: Union[List[str], pd.Series],
                         force_recompute: bool = False) -> np.ndarray:
        cache_file = self.cache_dir / f'{self.encoder_name}_{hospital}.npy'
        if cache_file.exists() and not force_recompute:
            embeddings = np.load(cache_file)
            if len(embeddings) == len(texts):
                return embeddings

        embeddings = self.encode(texts, show_progress=True)
        np.save(cache_file, embeddings)
        return embeddings

    def load_cached_embeddings(self, hospital: str) -> np.ndarray:
        cache_file = self.cache_dir / f'{self.encoder_name}_{hospital}.npy'
        if not cache_file.exists():
            raise FileNotFoundError(f"Embeddings not found: {cache_file}")
        return np.load(cache_file)

    def get_embedding_stats(self, embeddings: np.ndarray) -> dict:
        return {
            'shape': embeddings.shape,
            'dim': embeddings.shape[1],
            'n_samples': embeddings.shape[0],
            'mean': float(embeddings.mean()),
            'std': float(embeddings.std()),
            'min': float(embeddings.min()),
            'max': float(embeddings.max()),
            'has_nan': bool(np.isnan(embeddings).any()),
            'has_inf': bool(np.isinf(embeddings).any())
        }


class TextEncoderManager:
    """Text encoder manager"""

    def __init__(self, config=None):
        self.config = config if config is not None else get_config()
        self._encoders = {}

    def get_encoder(self, encoder_name: str) -> TransformerTextEncoder:
        if encoder_name not in self._encoders:
            self._encoders[encoder_name] = TransformerTextEncoder(encoder_name, self.config)
        return self._encoders[encoder_name]

    def encode_all_hospitals(self, encoder_name: str, force_recompute: bool = False):
        from .data_loader import DataLoader

        encoder = self.get_encoder(encoder_name)
        loader = DataLoader(self.config)

        for hospital in self.config.hospitals:
            data = loader.load_hospital_data(hospital)
            encoder.encode_and_cache(
                hospital,
                data['text_local'],
                force_recompute=force_recompute
            )


