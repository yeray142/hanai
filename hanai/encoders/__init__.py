"""Quantum encoding methods for image data.

This module provides various quantum encoding implementations for processing image data,
including the NEQR (Novel Enhanced Quantum Representation) embedding method.
"""

from .neqr_embedding import neqr_embedding
from .frqi_embedding import frqi_embedding

__all__ = ['neqr_embedding', 'frqi_embedding']