"""Object-centric latent world model (OC-WM), inspired by LeWM / JEPA.

One latent per obstacle, encoded from its noisy 2 s measurement history, class, radius
and the UAV state relative to it. The predictor rolls the latent forward conditioned on
the UAV motion (the "action"), so the model learns how obstacles REACT to the UAV.
A variance-covariance anti-collapse term regularises the latent space; the decoder is
only used to read positions out for the planners.
"""
