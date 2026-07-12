# Quark Product Demo

This directory contains the reproducible motion-design demo for Quark.

The film stays within the implemented product boundary: typed local assistant
interaction, camera-based attention state, deterministic conversation
preemption, the production warning recording, explicit recovery, and the QNX
supervisor story. It deliberately does not stage a live wake-word interaction,
because the current target has no microphone attached.

Render the final 1080p H.264 deliverable and poster:

```sh
python3 render_demo.py
```

Outputs:

- `quark-product-demo.mp4` — 1920x1080, 30 fps, H.264/AAC
- `quark-product-demo-poster.png` — shareable 16:9 poster frame

The renderer uses Pillow, NumPy, and FFmpeg. The warning at the safety moment is
the real `assets/warnings/not-focused.wav` shipped with Quark.

