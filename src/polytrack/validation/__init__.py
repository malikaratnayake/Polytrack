"""Track review, labelling and evaluation: the Validation stage of the desktop
app, plus the helpers the command-line tools share.

Dependency layers (so headless installs never import Qt or pandas):
  configpath / discovery / scoring / evaluate / feedback  -> stdlib only
  compare / mot / visits / stats / verifier                -> + numpy/scipy
  tracks / dataset                                         -> + pandas, cv2
  video / screen                                           -> + PySide6
"""
