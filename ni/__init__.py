"""NI - Natural Intelligence.

A brain-mechanism simulation, not an LLM wrapper: spiking neurons,
Hebbian/STDP synapses, neuromodulation, oscillations, emotional
tagging, memory systems, and thalamic attention gating.
"""

from .brain import NIBrain

__all__ = ["NIBrain"]
__version__ = "0.2.0"
