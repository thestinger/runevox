"""RuneVox v6 research package: unified strictly-causal harmonic-prior acoustic-to-waveform TTS."""
import os

if not os.environ.get("PYTHONPYCACHEPREFIX"):
    raise RuntimeError("Set PYTHONPYCACHEPREFIX=/scratch/runevox/pycache or launch via ./research/runevox_v6/run.sh")
