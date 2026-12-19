"""NI - Natural Intelligence.

A brain-mechanism simulation, not an LLM wrapper: spiking neurons,
Hebbian/STDP synapses, neuromodulation, oscillations, emotional
tagging, memory systems, and thalamic attention gating.
"""

from .brain import NIBrain
from .conversation import TalkableBrain

__all__ = ["NIBrain", "TalkableBrain"]
__version__ = "0.11.0"
